"""Power-normalized diagonal Jones data for aligned mirror-symmetric cells."""
import numpy as np

def axis_flux(p):
    p=np.asarray(p)[0,0]
    return np.array([np.mean(.5*np.real(p[0]*p[3].conj())),np.mean(-.5*np.real(p[1]*p[2].conj()))],dtype=float)

def extract(up,tr,uniform,bare_e):
    incident=axis_flux(uniform)
    if np.any(incident<=0):raise ValueError('Both circular-input axis powers must be positive')
    powers=axis_flux(tr)/incident;reflection=-axis_flux(up-uniform)/incident
    if np.any(powers<0):raise ValueError('Negative axis transmission')
    mean=np.asarray(tr)[0,0,:2].mean(axis=(1,2,3))
    phases=np.angle(mean/np.asarray(bare_e));jones=np.sqrt(powers)*np.exp(1j*phases)
    c=(jones[0]-jones[1])/2;a=(jones[0]+jones[1])/2
    result=dict(power_x=float(powers[0]),power_y=float(powers[1]),
        amplitude_x=float(abs(jones[0])),amplitude_y=float(abs(jones[1])),
        phase_x_deg=float(np.rad2deg(phases[0])),phase_y_deg=float(np.rad2deg(phases[1])),
        reflection_x=float(reflection[0]),reflection_y=float(reflection[1]),
        energy_x=float(powers[0]+reflection[0]),energy_y=float(powers[1]+reflection[1]),
        max_axis_energy_error=float(np.max(abs(powers+reflection-1))),
        jxx_real=float(jones[0].real),jxx_imag=float(jones[0].imag),
        jyy_real=float(jones[1].real),jyy_imag=float(jones[1].imag),
        c_real=float(c.real),c_imag=float(c.imag),a_real=float(a.real),a_imag=float(a.imag),
        cross_power=float(abs(c)**2),co_power=float(abs(a)**2),
        converted_phase_deg=float(np.angle(c,deg=True)) if abs(c)>1e-12 else None,
        phase_mod_pi_deg=float(np.rad2deg(np.angle(c)%np.pi)) if abs(c)>1e-12 else None,
        raw_power_overshoot=bool(np.any(powers>1) or abs(c)**2>1))
    return result

def compare(a,b):
    power=max(abs(a[k]-b[k]) for k in ['power_x','power_y','cross_power','co_power'])
    phase=max(abs((a[k]-b[k]+180)%360-180) for k in ['phase_x_deg','phase_y_deg'])
    energy=max(a['max_axis_energy_error'],b['max_axis_energy_error'])<.005
    return dict(max_power_change=power,max_axis_phase_change_deg=phase,axis_energy_gate=energy,
        passed=bool(power<.005 and phase<2 and energy))
