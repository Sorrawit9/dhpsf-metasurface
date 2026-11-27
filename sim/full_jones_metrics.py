"""Full power-normalized Jones extraction from two independent linear inputs."""
import numpy as np

def flux(p):
    p=np.asarray(p)[0,0]
    return float(np.mean(.5*np.real(p[0]*p[3].conj()-p[1]*p[2].conj())))

def extract_full(runs,refs):
    J=np.zeros((2,2),complex);T=[];R=[]
    for col,(run,ref) in enumerate(zip(runs,refs)):
        t=flux(run['transmitted'])/float(ref['incident_flux'])
        r=-flux(run['upstream']-ref['upstream'])/float(ref['incident_flux'])
        vec=run['transmitted'][0,0,:2].mean(axis=(1,2,3))/complex(ref['bare_e'])*np.sqrt(float(ref['bare_T']))
        if t<0 or np.sum(abs(vec)**2)<=0:raise ValueError('Invalid column transmission')
        J[:,col]=vec*np.sqrt(t/np.sum(abs(vec)**2));T.append(t);R.append(r)
    U=np.array([[1,1],[1j,-1j]])/np.sqrt(2);C=U.conj().T@J@U
    return dict(jones_real=J.real.tolist(),jones_imag=J.imag.tolist(),
        transmission_x=T[0],transmission_y=T[1],reflection_x=R[0],reflection_y=R[1],
        energy_x=T[0]+R[0],energy_y=T[1]+R[1],max_axis_energy_error=max(abs(T[i]+R[i]-1) for i in range(2)),
        amplitude_x=float(abs(J[0,0])),amplitude_y=float(abs(J[1,1])),
        phase_x_deg=float(np.angle(J[0,0],deg=True)),phase_y_deg=float(np.angle(J[1,1],deg=True)),
        cross_plus_to_minus=float(abs(C[1,0])**2),cross_minus_to_plus=float(abs(C[0,1])**2),
        co_plus=float(abs(C[0,0])**2),co_minus=float(abs(C[1,1])**2),
        cross_power_mean=float((abs(C[1,0])**2+abs(C[0,1])**2)/2),
        phase_mod_pi_deg=float(np.rad2deg(np.angle(C[1,0])%np.pi)),
        off_diagonal_power_max=float(max(abs(J[0,1])**2,abs(J[1,0])**2)),
        raw_power_overshoot=bool(max(T+[float(abs(C[0,1])**2),float(abs(C[1,0])**2)])>1))

def compare_full(a,b):
    power=max(abs(a[k]-b[k]) for k in ['transmission_x','transmission_y','cross_plus_to_minus','cross_minus_to_plus'])
    phase=max(abs((a[k]-b[k]+180)%360-180) for k in ['phase_x_deg','phase_y_deg'])
    energy=max(a['max_axis_energy_error'],b['max_axis_energy_error'])<.005
    return dict(max_power_change=power,max_diagonal_phase_change_deg=phase,axis_energy_gate=energy,
        passed=bool(power<.005 and phase<2 and energy))
