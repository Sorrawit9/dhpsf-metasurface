"""Noiseless end-to-end wavefront recovery using the latest full-chip pupil."""
from pathlib import Path
import gc,json,time
import numpy as np
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim_full_chip as chip
from audit_whole_lens_efficiency import asm_transfer
from chip_energy_metrics import memory_light_intensity
from wavefront_decoder import measure_shift,recover_phase

B=Path(__file__).parent
SOURCE=B/'leakage_search_20261015/design'
OUT=B/'wavefront_recovery_20261015'
CASES=['flat_control','tilt_xy','defocus','astigmatism','sinusoidal']

def wavefront(name,x,y):
    k=2*np.pi/chip.WL
    if name=='flat_control':return np.zeros(np.broadcast_shapes(x.shape,y.shape)),0*x+0*y,0*x+0*y
    if name=='tilt_xy':
        gx=k*np.sin(np.deg2rad(.5));gy=k*np.sin(np.deg2rad(-.25))
        return gx*x+gy*y,0*x+0*y+gx,0*x+0*y+gy
    if name=='defocus':return k*(x*x+y*y)/(2*100000),k*x/100000+0*y,k*y/100000+0*x
    if name=='astigmatism':return 8*(x*x-y*y)/720**2,16*x/720**2+0*y,-16*y/720**2+0*x
    w=2*np.pi/1440
    return 3*np.cos(w*x)*np.cos(w*y),-3*w*np.sin(w*x)*np.cos(w*y),-3*w*np.cos(w*x)*np.sin(w*y)

def crop(image,axis,cx,cy):
    ix=abs(axis-cx)<30;iy=abs(axis-cy)<30
    return image[np.ix_(iy,ix)],axis[ix]-cx,axis[iy]-cy

def main():
    tick=time.perf_counter();OUT.mkdir(exist_ok=True)
    affinity=psutil.Process().cpu_affinity();assert len(affinity)==4
    (OUT/'cpu_runtime.json').write_text(json.dumps(dict(allowed_cpu_ids=affinity,pid=psutil.Process().pid),indent=2))
    # Raw phase and image formation are independent of recovery and ground truth scoring.
    saved=np.load(SOURCE/'effective_chip_pupil.npz');axis=saved['axis_um']
    c=saved['cross_coefficient'];a=saved['co_coefficient'];theta=saved['rotation_rad']
    camera_axis=np.load(SOURCE/'camera_tilt_0.npz')['camera_axis_um']
    H=asm_transfer(chip.N,chip.PITCH*1e-6)
    summaries=[]
    for name in CASES:
        ready=OUT/f'camera_{name}.npz'
        if not ready.exists():
            if name=='flat_control':
                old=np.load(SOURCE/'camera_tilt_0.npz');images={ch:old[ch] for ch in ['LCP','RCP']}
            else:
                phase=wavefront(name,axis[None,:],axis[:,None])[0]
                ramp=np.exp(1j*phase).astype(np.complex64);del phase
                I=memory_light_intensity(a*ramp,H);co=chip.camera_integrate(I);del I;gc.collect()
                images={}
                for ch,hand in [('LCP',1),('RCP',-1)]:
                    pupil=(c*np.exp(hand*2j*theta)*ramp).astype(np.complex64)
                    I=memory_light_intensity(pupil,H);del pupil
                    images[ch]=chip.camera_integrate(I)+co;del I;gc.collect()
                del ramp,co;gc.collect()
            np.savez_compressed(ready,**images,camera_axis_um=camera_axis)
            print('FORWARD_COMPLETE '+name,flush=True)
        reference=np.load(SOURCE/'camera_tilt_0.npz');images=np.load(ready)
        for ch in ['LCP','RCP']:
            coords=np.arange(-680,681,80) if ch=='LCP' else np.arange(-640,641,80)
            n=len(coords);gx=np.empty((n,n));gy=np.empty_like(gx);rows=[]
            for j,cy in enumerate(coords):
                for i,cx in enumerate(coords):
                    ref,x,y=crop(reference[ch],camera_axis,cx,cy)
                    img,_,_=crop(images[ch],camera_axis,cx,cy)
                    result=measure_shift(ref,img,x,y);sx,sy=np.array(result['shift_um'])/chip.F
                    factor=(2*np.pi/chip.WL)/np.sqrt(1+sx*sx+sy*sy)
                    gx[j,i]=factor*sx;gy[j,i]=factor*sy
                    rows.append(dict(centre_um=[int(cx),int(cy)],**result))
            phase=recover_phase(gx,gy,80.)
            X,Y=np.meshgrid(coords,coords);truth,tx,ty=wavefront(name,X,Y);truth=truth-truth.mean()
            error=phase-truth;inner=(abs(X)<=480)&(abs(Y)<=480)
            rms=float(np.sqrt(np.mean(error**2)));rmsinner=float(np.sqrt(np.mean(error[inner]**2)))
            row=dict(case=name,channel=ch,apertures=n*n,phase_rmse_rad=rms,phase_rmse_waves=rms/(2*np.pi),
                opd_rmse_nm=rms*532/(2*np.pi),central_phase_rmse_rad=rmsinner,
                phase_peak_to_valley_error_rad=float(np.ptp(error)),input_phase_rms_rad=float(np.std(truth)),
                gradient_rmse_rad_per_um=float(np.sqrt(np.mean((gx-tx)**2+(gy-ty)**2))),
                failed_fits=sum(not r['converged'] or r['at_bound'] for r in rows),
                median_image_fit_rmse=float(np.median([r['rmse'] for r in rows])))
            summaries.append(row)
            np.savez_compressed(OUT/f'reconstruction_{name}_{ch}.npz',axis_um=coords,input_phase_rad=truth,recovered_phase_rad=phase,error_rad=error,gx=gx,gy=gy,true_gx=tx,true_gy=ty)
            (OUT/f'readout_{name}_{ch}.json').write_text(json.dumps(rows,indent=2))
            print('RECOVERY '+json.dumps(row),flush=True)
            fig,axes=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
            lim=max(float(abs(truth).max()),float(abs(phase).max()),.01)
            for ax,im,title in zip(axes,[truth,phase,error],['Known input','Recovered (piston removed)','Recovered minus input']):
                scale=max(float(abs(error).max()),.001) if title.startswith('Recovered minus') else lim
                h=ax.imshow(im,origin='lower',extent=[coords[0]-40,coords[-1]+40]*2,cmap='RdBu_r',vmin=-scale,vmax=scale)
                ax.set(title=title,xlabel='x (um)',ylabel='y (um)');fig.colorbar(h,ax=ax,label='Phase (rad)')
            fig.suptitle(f'{name} / {ch}: RMS error {rms:.4f} rad = {rms/(2*np.pi):.4f} waves')
            fig.savefig(OUT/f'{name}_{ch}.png',dpi=150);plt.close(fig)
        result=dict(status='RUNNING' if name!=CASES[-1] else 'COMPLETE',cases=summaries,elapsed_seconds=time.perf_counter()-tick,
            method='Full chip local Jones + ASM, 1.67 um pixel integration; separate LCP/RCP inputs, normal-incidence reference template translation, least-squares gradient integration.',
            removed_mode='Piston only; no removal of tilt, defocus or fitted truth modes.',
            limitations=['No detector noise, blind PSF identity classification, simultaneous LP decoding or original-paper decoder.',
                         'Normal-incidence post responses fixed; no all-post Maxwell, angular material response or glass/adhesive stack.',
                         'Truth assessed at complete subaperture centres; subaperture averaging and finite sampling remain part of error.',
                         'Known aperture identities, bounded shift search +/-8 um; not a +/-9.4 degree dynamic-range test.',
                         'Synthetic reference calibration on the same physical model is optimistic relative to experimental calibration.'])
        (OUT/'results.json').write_text(json.dumps(result,indent=2))
    lines=['# Noiseless wavefront recovery','',result['method'],'','Piston is removed; tilt and curvature are retained.','',
           '| Input | Channel | Phase RMS error (rad) | OPD RMS (nm) | Failed fits |','|---|---|---:|---:|---:|']
    for r in summaries:lines.append(f'| {r["case"]} | {r["channel"]} | {r["phase_rmse_rad"]:.5f} | {r["opd_rmse_nm"]:.3f} | {r["failed_fits"]} |')
    lines+=['','## Limits',*['- '+s for s in result['limitations']]]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('WAVEFRONT_RECOVERY_COMPLETE',flush=True)

if __name__=='__main__':main()
