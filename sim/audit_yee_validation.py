"""Audit material parity, raw Jones data, time/mesh checks, and readiness."""
from pathlib import Path
import json
import numpy as np

B=Path(__file__).parent;ROOT=B/'yee_validation_20261016'

def flux(p):
    p=np.asarray(p)[0,0]
    return float(np.real(p[0]*p[3].conj()-p[1]*p[2].conj()).mean()/2)

def difference(a,b):
    power=max(abs(a[k]-b[k]) for k in ['transmission_x','transmission_y','cross_plus_to_minus','cross_minus_to_plus'])
    phase=max(abs((a[k]-b[k]+180)%360-180) for k in ['phase_x_deg','phase_y_deg'])
    return dict(max_power_change=power,max_phase_change_deg=phase)

def main():
    checks=[];mirrors=[];reference_checks=[];time_checks=[]
    for grid,shapes in [('dx125',[(200,200),(100,225)]),('dx833',[(100,225)])]:
        root=ROOT/grid;refs=[dict(np.load(root/f'reference_{pol}.npz')) for pol in ['x','y']]
        for ref in refs:
            error=abs(float(ref['bare_T'])+float(ref['bare_R'])-1)
            fresnel=abs(float(ref['bare_T'])-4*1.46/(1+1.46)**2)
            reference_checks.append(dict(grid=grid,energy_error=error,fresnel_error=fresnel,passed=error<.001 and fresnel<.002))
        for w,l in shapes:
            folder=root/f'{w}x{l}';material=np.load(folder/'material.npz')
            original=material['original_inverse'];mapped=material['yee_inverse']
            mask=np.isclose(original[0],1/2.2**2,atol=1e-7,rtol=0);coords=np.where(mask)
            dx=12.5 if grid=='dx125' else 350/42
            sizes=[(int(c.max())-int(c.min())+1)*dx for c in coords]
            np.testing.assert_allclose(sizes,[w,l,1000],atol=1e-8)
            defect=0.
            for comp in range(3):
                for axis in [0,1]:
                    twice_center=int(coords[axis].min()+coords[axis].max()+1)
                    indices=(twice_center-(1 if comp==axis else 0)-np.arange(mapped.shape[axis+1]))%mapped.shape[axis+1]
                    defect=max(defect,float(np.max(abs(mapped[comp]-np.take(mapped[comp],indices,axis=axis)))))
            assert defect<1e-7
            mirrors.append(dict(grid=grid,shape_nm=[w,l],material_mirror_defect=defect,geometry_sizes_nm=sizes))
            for duration in [400,800,1600]:
                row=json.loads((folder/f'time{duration}.json').read_text())
                J=np.array(row['jones_real'])+1j*np.array(row['jones_imag'])
                for k,pol in enumerate(['x','y']):
                    raw=np.load(folder/f'{pol}_{duration}.npz');ref=refs[k]
                    T=flux(raw['transmitted'])/float(ref['incident_flux']);R=-flux(raw['upstream']-ref['upstream'])/float(ref['incident_flux'])
                    assert abs(T-row[f'transmission_{pol}'])<1e-7 and abs(R-row[f'reflection_{pol}'])<1e-7
                    assert abs(np.sum(abs(J[:,k])**2)-T)<1e-7
                    E=raw['transmitted'][0,0,:2].mean(axis=(1,2,3))/complex(ref['bare_e'])
                    for i in range(2):
                        if abs(J[i,k])>1e-7:assert abs(np.angle(J[i,k]/E[i],deg=True))<1e-4
                U=np.array([[1,1],[1j,-1j]])/np.sqrt(2);C=U.conj().T@J@U
                assert abs(abs(C[1,0])**2-row['cross_plus_to_minus'])<1e-7
                checks.append(dict(grid=grid,shape_nm=[w,l],duration_fs=duration))
            a=json.loads((folder/'time800.json').read_text());b=json.loads((folder/'time1600.json').read_text())
            delta=difference(a,b);energy=max(a['max_axis_energy_error'],b['max_axis_energy_error'])<.005
            delta.update(grid=grid,shape_nm=[w,l],axis_energy_pass=energy,
                symmetry_pass=bool(a['symmetry_pass'] and b['symmetry_pass']),
                final_no_power_overshoot=not b['raw_power_overshoot'])
            delta['passed']=delta['max_power_change']<.005 and delta['max_phase_change_deg']<2 and energy and delta['symmetry_pass'] and delta['final_no_power_overshoot']
            time_checks.append(delta)
    coarse=json.loads((ROOT/'dx125/100x225/time1600.json').read_text())
    fine=json.loads((ROOT/'dx833/100x225/time1600.json').read_text())
    mesh=difference(coarse,fine);mesh['passed']=mesh['max_power_change']<.02 and mesh['max_phase_change_deg']<5
    linearity=json.loads((ROOT/'dx125/superposition_validation.json').read_text())
    ready=all(r['passed'] for r in reference_checks+time_checks) and mesh['passed'] and linearity['passed']
    result=dict(ready_for_library_sweep=bool(ready),material_layout='electric_yee_dual_average_v1',
        status='PASS_REPRESENTATIVE_CHECKS' if ready else 'HOLD_FOR_MORE_VALIDATION',
        reference_checks=reference_checks,time_checks=time_checks,mesh_check=mesh,linearity_check=linearity,
        material_checks=mirrors,raw_matrix_snapshots_verified=len(checks),raw_input_snapshots_verified=2*len(checks),
        scope='Representative cells only; other geometries need their own temporal/energy screens. n=2.2 remains assumed.')
    (ROOT/'PRE_SWEEP_GATE.json').write_text(json.dumps(result,indent=2))
    old=json.loads((B/'library_n22_fulljones_20261016/PRE_SWEEP_GATE.json').read_text())
    old.update(ready_for_library_sweep=False,status='RETIRED_MATERIAL_LAYOUT',replacement_gate=str(ROOT/'PRE_SWEEP_GATE.json'))
    (B/'library_n22_fulljones_20261016/PRE_SWEEP_GATE.json').write_text(json.dumps(old,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
    old_square=json.loads((B/'library_n22_fulljones_20261016/pre_sweep_tests/square_metrics.json').read_text())
    oldJ=np.array(old_square['jones_real'])+1j*np.array(old_square['jones_imag'])
    oldratio=max(abs(oldJ[0,1])/abs(oldJ[1,1]),abs(oldJ[1,0])/abs(oldJ[0,0]))
    new_square=json.loads((ROOT/'dx125/200x200/time400.json').read_text())
    axs[0].bar(['Old shared map','Yee-aligned map'],[oldratio,max(new_square['relative_cross_amplitude'],1e-16)],color=['tab:red','tab:blue'])
    axs[0].set(yscale='log',ylabel='Square-cell cross amplitude / diagonal',title='400 fs / unchanged material n=2.2')
    axs[0].axhline(1e-4,color='k',ls=':')
    for grid,label in [('dx125','12.5 nm'),('dx833','8.333 nm')]:
        rows=[json.loads((ROOT/grid/'100x225'/f'time{t}.json').read_text()) for t in [400,800,1600]]
        axs[1].plot([.4,.8,1.6],[r['cross_power_mean']*100 for r in rows],'o-',label=label)
        for pol,style in [('x','-'),('y','--')]:axs[2].plot([.4,.8,1.6],[100*r[f'energy_{pol}'] for r in rows],style,marker='o',label=f'{label} / {pol}')
    axs[1].set(xlabel='Total simulation time (ps)',ylabel='Mean converted incident power (%)',title='100 x 225 nm / corrected layout');axs[1].legend()
    axs[2].axhspan(99.5,100.5,color='green',alpha=.1);axs[2].set(xlabel='Total simulation time (ps)',ylabel='T + R per input (%)',title='Energy closure');axs[2].legend(fontsize=8)
    for ax in axs:ax.grid(alpha=.2)
    fig.suptitle('Representative physics validation / full Jones / 8 CPU cores')
    fig.savefig(ROOT/'validation_overview.png',dpi=160);plt.close(fig)
    lines=['# Representative material-layout validation','',f'Ready for a new trial sweep: {ready}',
        'Old layout and old five-entry trial are retired; they were not overwritten.','',json.dumps(result,indent=2)]
    (ROOT/'REPORT.md').write_text('\n'.join(lines))
    print('YEE_GATE '+json.dumps(dict(ready=bool(ready),mesh=mesh,time_checks=time_checks)),flush=True)

if __name__=='__main__':main()
