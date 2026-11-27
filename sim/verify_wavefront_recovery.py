"""Recompute reported errors from saved readouts, without propagating again."""
import json
import hashlib
import numpy as np
from scipy.sparse.linalg import lsmr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sim_wavefront_recovery import OUT,SOURCE,CASES,wavefront
from wavefront_decoder import recover_phase

def main():
    result=json.loads((OUT/'results.json').read_text());assert result['status']=='COMPLETE'
    assert len(result['cases'])==10
    assert len(json.loads((OUT/'cpu_runtime.json').read_text())['allowed_cpu_ids'])==4
    checks=[]
    for row in result['cases']:
        name=row['case'];ch=row['channel'];data=np.load(OUT/f'reconstruction_{name}_{ch}.npz')
        axis=data['axis_um'];X,Y=np.meshgrid(axis,axis)
        true,tx,ty=wavefront(name,X,Y);true-=true.mean()
        recovered=recover_phase(data['gx'],data['gy'],80.)
        assert np.allclose(true,data['input_phase_rad'])
        assert np.allclose(recovered,data['recovered_phase_rad'],atol=1e-9)
        error=recovered-true;rms=float(np.sqrt(np.mean(error**2)))
        assert np.isclose(rms,row['phase_rmse_rad'],atol=1e-10)
        assert abs(recovered.mean())<1e-10
        assert np.isfinite(error).all() and row['failed_fits']==0
        rows=json.loads((OUT/f'readout_{name}_{ch}.json').read_text())
        assert len(rows)==row['apertures']==len(axis)**2
        assert max(r['rmse'] for r in rows)<.03,'Poor rigid template match: inspect images'
        # Recreate gradients using only measured spot shifts, not input truth.
        shifts=np.array([r['shift_um'] for r in rows]).reshape(len(axis),len(axis),2)/470.
        converted=(2*np.pi/.532)*shifts/np.sqrt(1+(shifts**2).sum(axis=-1,keepdims=True))
        assert np.allclose(converted[:,:,0],data['gx']) and np.allclose(converted[:,:,1],data['gy'])
        oracle=recover_phase(tx,ty,80.)
        oracle_rms=float(np.sqrt(np.mean((oracle-true)**2)))
        checks.append(dict(case=name,channel=ch,phase_rmse_rad=rms,ideal_gradient_sampling_only_rmse_rad=oracle_rms,
                           max_image_fit_rmse=max(r['rmse'] for r in rows)))
    flat=[r for r in checks if r['case']=='flat_control'];assert all(r['phase_rmse_rad']<1e-10 for r in flat)
    fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
    for j,ch in enumerate(['LCP','RCP']):
        for i,name in enumerate(['tilt_xy','defocus','sinusoidal']):
            data=np.load(OUT/f'reconstruction_{name}_{ch}.npz');axis=data['axis_um']
            error=data['error_rad']*532/(2*np.pi)
            limit=max(float(abs(error).max()),.01)
            h=axes[j,i].imshow(error,origin='lower',extent=[axis[0]-40,axis[-1]+40]*2,cmap='RdBu_r',vmin=-limit,vmax=limit)
            row=next(r for r in result['cases'] if r['case']==name and r['channel']==ch)
            axes[j,i].set(title=f'{ch} / {name}: RMS {row["opd_rmse_nm"]:.2f} nm',xlabel='x (um)',ylabel='y (um)')
            fig.colorbar(h,ax=axes[j,i],label='Optical-path error (nm)')
    fig.suptitle('Noiseless wavefront recovery: known input vs image-decoded output\nOnly piston removed; separate circular inputs; local Jones + ASM')
    fig.savefig(OUT/'recovery_summary.png',dpi=155);plt.close(fig)
    data=np.load(OUT/'reconstruction_defocus_LCP.npz');axis=data['axis_um']
    fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    for ax,key,title in zip(axes,['input_phase_rad','recovered_phase_rad','error_rad'],['Known input','Recovered','Difference']):
        value=data[key];limit=max(float(abs(value).max()),.001)
        h=ax.imshow(value,origin='lower',extent=[axis[0]-40,axis[-1]+40]*2,cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set(title=title,xlabel='x (um)',ylabel='y (um)');fig.colorbar(h,ax=ax,label='Phase (rad)')
    fig.suptitle('Curved wavefront / LCP: 0.0529 rad RMS error (4.48 nm optical path)\nPiston removed; difference uses a finer colour scale')
    fig.savefig(OUT/'defocus_comparison.png',dpi=155);plt.close(fig)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE/'effective_chip_pupil.npz',SOURCE/'camera_tilt_0.npz']}
    verification=dict(status='PASS_NUMERICAL_RECOVERY_CHECKS',checks=checks,source_sha256=hashes,
        inputs=dict(tilt_xy='Synthetic phase slope equivalent to x=+0.5 deg, y=-0.25 deg in air',
                    defocus='Quadratic phase k*(x*x+y*y)/(2*R), R=100 mm',
                    astigmatism='Phase 8*(x*x-y*y)/(720 um)^2 rad',
                    sinusoidal='Phase 3*cos(2*pi*x/1440 um)*cos(2*pi*y/1440 um) rad'),
        scope='Independent recalculation of readout conversion, phase integration and error metrics; no measured-chip accuracy claim.')
    (OUT/'VERIFICATION.json').write_text(json.dumps(verification,indent=2))
    report=OUT/'REPORT.md'
    extra=['','## Input definitions',*['- '+k+': '+v for k,v in verification['inputs'].items()],
           '', '## Decoder regression',
           'Initial sparse translation seeds sometimes aligned only one lobe in the LCP defocus case. This was reproduced with independent analytic two-Gaussian images and fixed by full-image cross-correlation initialization. Initial results are retained in initial_sparse_seed_results.json; final results use the corrected decoder for every case.',
           '', 'Numerical verification: all 10 readouts recomputed from measured shifts, all phase RMS metrics reproduced, no failed/bound fits, and maximum per-patch peak-normalized RMS below the operational 0.03 image-quality flag. This is not an experimental accuracy specification.',
           '', 'The flat control compares the identical reference exposure to itself; its zero error is a consistency check, not evidence of real-device zero error.']
    text=report.read_text().split('\n## Input definitions')[0]
    report.write_text(text+'\n'.join(extra)+'\n')
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
