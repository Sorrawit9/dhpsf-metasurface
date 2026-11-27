"""Gaussian noise sweep and coherent-LP, known-layout wavefront readout.

LP outputs add coherent co/cross fields within each spin, then intensities
between orthogonal spins. LP is not an average of circular-input intensities.
"""
from pathlib import Path
import json,gc,time,hashlib
import numpy as np
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim_full_chip as chip
from audit_whole_lens_efficiency import asm_transfer
from finish_leakage_design import propagate
from sim_wavefront_recovery import SOURCE,OUT as CLEAN,wavefront,crop
from wavefront_decoder import measure_shift,recover_phase

OUT=Path(__file__).parent/'wavefront_noise_20261015'
SEEDS=[123,456,789]

def add_camera_noise(image,reference_peak,fraction,seed):
    rng=np.random.default_rng(seed);sigma=float(reference_peak*fraction)
    raw=np.asarray(image,dtype=float)+rng.normal(0.,sigma,size=image.shape)
    return np.clip(raw,0.,255.).astype(np.float32),dict(sigma_gray=sigma,
        fraction_of_reference_peak=fraction,seed=seed,
        fraction_clipped_low=float(np.mean(raw<0)),fraction_clipped_high=float(np.mean(raw>255)))

def acquire_lp():
    missing=[name for name in ['tilt_xy','defocus'] if not (OUT/f'LP_camera_{name}.npz').exists()]
    flat=np.load(SOURCE/'camera_tilt_0.npz');axis_camera=flat['camera_axis_um']
    np.savez_compressed(OUT/'LP_camera_flat.npz',LP=flat['LP'],camera_axis_um=axis_camera)
    if not missing:return
    g=np.load(SOURCE/'effective_chip_pupil.npz');axis=g['axis_um'];c=g['cross_coefficient'];a=g['co_coefficient'];theta=g['rotation_rad']
    H=asm_transfer(chip.N,chip.PITCH*1e-6)
    for name in missing:
        phase=wavefront(name,axis[None,:],axis[:,None])[0];ramp=np.exp(1j*phase).astype(np.complex64);del phase
        co=propagate(a*ramp,H);lp=np.zeros(H.shape,np.float32)
        for hand in [1,-1]:
            pupil=(c*np.exp(hand*2j*theta)*ramp).astype(np.complex64)
            cross=propagate(pupil,H);del pupil
            lp+=.5*np.abs(co+cross)**2;del cross;gc.collect()
        camera=chip.camera_integrate(lp)
        assert np.isfinite(camera).all() and camera.min()>=0
        np.savez_compressed(OUT/f'LP_camera_{name}.npz',LP=camera,camera_axis_um=axis_camera)
        del ramp,co,lp;gc.collect();print('COHERENT_LP_FORWARD '+name,flush=True)
    del H,g;gc.collect()

def recover_image(reference,image,axis,ch,name):
    coords=np.arange(-680,681,80) if ch=='LCP' else np.arange(-640,641,80)
    n=len(coords);gx=np.empty((n,n));gy=np.empty_like(gx);rows=[]
    for j,cy in enumerate(coords):
        for i,cx in enumerate(coords):
            ref,x,y=crop(reference,axis,cx,cy);img,_,_=crop(image,axis,cx,cy)
            fit=measure_shift(ref,img,x,y);sx,sy=np.array(fit['shift_um'])/chip.F
            factor=(2*np.pi/chip.WL)/np.sqrt(1+sx*sx+sy*sy)
            gx[j,i]=sx*factor;gy[j,i]=sy*factor;rows.append(dict(centre_um=[int(cx),int(cy)],**fit))
    reconstructed=recover_phase(gx,gy,80.)
    X,Y=np.meshgrid(coords,coords);truth=wavefront(name,X,Y)[0];truth-=truth.mean()
    error=reconstructed-truth;rms=float(np.sqrt(np.mean(error**2)))
    info=dict(phase_rmse_rad=rms,opd_rmse_nm=rms*532/(2*np.pi),
              failed_fits=sum(not r['converged'] or r['at_bound'] for r in rows),
              high_residual_fits=sum(r['rmse']>.03 for r in rows),apertures=n*n,
              max_image_fit_rmse=max(r['rmse'] for r in rows))
    arrays=dict(axis_um=coords,input_phase_rad=truth,recovered_phase_rad=reconstructed,error_rad=error,gx=gx,gy=gy)
    return info,arrays,rows

def summarize(rows):
    groups=[]
    keys=sorted(set((r['case'],r['input'],r['channel'],r['noise_fraction']) for r in rows))
    for name,mode,ch,noise in keys:
        selected=[r for r in rows if (r['case'],r['input'],r['channel'],r['noise_fraction'])==(name,mode,ch,noise)]
        values=[r['opd_rmse_nm'] for r in selected]
        groups.append(dict(case=name,input=mode,channel=ch,noise_fraction=noise,repeats=len(selected),
            mean_opd_rmse_nm=float(np.mean(values)),min_opd_rmse_nm=min(values),max_opd_rmse_nm=max(values),
            std_opd_rmse_nm=float(np.std(values,ddof=1)) if len(values)>1 else 0.,
            failed_fits_total=sum(r['failed_fits'] for r in selected),high_residual_fits_total=sum(r['high_residual_fits'] for r in selected)))
    return groups

def main():
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    affinity=psutil.Process().cpu_affinity();assert len(affinity)==4
    (OUT/'cpu_runtime.json').write_text(json.dumps(dict(allowed_cpu_ids=affinity,pid=psutil.Process().pid),indent=2))
    acquire_lp();results=[]
    jobs=[]
    for mode in ['LCP','RCP','LP']:
        for ch in (['LCP','RCP'] if mode=='LP' else [mode]):
            for frac in [0.,.01,.05]:
                for seed in ([123] if frac==0 else SEEDS):jobs.append(('defocus',mode,ch,frac,seed))
    jobs.extend([('tilt_xy','LP',ch,0.,123) for ch in ['LCP','RCP']])
    for name,mode,ch,frac,seed in jobs:
        tag=f'{name}_{mode}_{ch}_noise{frac:g}_seed{seed}'
        ready=OUT/f'{tag}.json'
        if ready.exists():results.append(json.loads(ready.read_text()));continue
        if mode=='LP':
            ref=np.load(OUT/'LP_camera_flat.npz');probe=np.load(OUT/f'LP_camera_{name}.npz');key='LP'
        else:
            ref=np.load(SOURCE/'camera_tilt_0.npz');probe=np.load(CLEAN/f'camera_{name}.npz');key=mode
        gain=200./float(ref[key].max());reference=ref[key]*gain
        image,noise=add_camera_noise(probe[key]*gain,200.,frac,seed)
        info,arrays,readout=recover_image(reference,image,ref['camera_axis_um'],ch,name)
        info.update(case=name,input=mode,channel=ch,noise_fraction=frac,seed=seed,noise=noise,
                    clean_reference_peak_gray=200.,gain=gain,readout_file=tag+'_readout.json',array_file=tag+'.npz')
        np.savez_compressed(OUT/(tag+'.npz'),**arrays)
        (OUT/(tag+'_readout.json')).write_text(json.dumps(readout,indent=2));ready.write_text(json.dumps(info,indent=2))
        results.append(info);print('NOISE_RECOVERY '+json.dumps({k:info[k] for k in ['case','input','channel','noise_fraction','seed','opd_rmse_nm','failed_fits','high_residual_fits']}),flush=True)
        (OUT/'progress.json').write_text(json.dumps(dict(completed=len(results),total=len(jobs),latest=info),indent=2))
    groups=summarize(results)
    result=dict(status='COMPLETE',runs=results,summary=groups,elapsed_seconds=time.perf_counter()-start,
        optical_model='Latest full-chip common Jones pupil + coherent ASM, co-polar leakage included, 1.67 um pixels.',
        noise_model='Independent additive Gaussian pixel noise, clipped to [0,255], continuous gray levels without quantization. Clean flat frame peak=200, sigma=0/2/10. Fixed exposure per input mode.',
        reference='Noiseless same-model normal-incidence reference; LP templates come from one common LP image.',
        limitations=['Only defocus R=100 mm has a noise sweep, 3 random seeds at each nonzero noise level; LP tilt x=0.5/y=-0.25 deg tested without noise.',
                     'Known layout and channel labels, +/-8 um translation window; no blind channel classification or large-displacement spot assignment.',
                     'Noise is an illustrative gray-level model, not measured camera photon/read/full-well calibration.',
                     'Each illumination mode is scaled to a flat-reference peak of 200 gray levels; comparisons equalize peak signal, not incident photon budget.',
                     'No Maxwell all-post coupling, physical oblique-angle library, glass/adhesive stack or experimental calibration.',
                     'LP probes use the same input wavefront in both circular components; independent vector-wavefront recovery is not tested.',
                     'Reference is clean; reference-image noise and calibration drift are not tested.'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,ch in zip(axes,['LCP','RCP']):
        for mode,label in [(ch,'Separate circular input'),('LP','Simultaneous LP input')]:
            r=sorted([r for r in groups if r['case']=='defocus' and r['input']==mode and r['channel']==ch],key=lambda r:r['noise_fraction'])
            ax.errorbar([r['noise_fraction']*100 for r in r],[r['mean_opd_rmse_nm'] for r in r],
                        yerr=[r['std_opd_rmse_nm'] for r in r],fmt='o-',capsize=4,label=label)
        ax.set(title=f'{ch} readout / curved wavefront',xlabel='Noise sigma / reference peak (%)',ylabel='Optical-path RMS error (nm)');ax.grid(alpha=.25);ax.legend()
    fig.suptitle('Noisy wavefront recovery: fixed exposure, clean calibration\n3 noise seeds per nonzero level; bars = sample SD, not confidence interval')
    fig.savefig(OUT/'noise_summary.png',dpi=165);plt.close(fig)
    lines=['# Gaussian noise and simultaneous LP recovery','',result['optical_model'],'',result['noise_model'],'',
           '| Input phase | Illumination | Readout | Noise sigma (%) | Repeats | Mean OPD RMS (nm) | Range (nm) | Failed fits |',
           '|---|---|---|---:|---:|---:|---|---:|']
    for r in groups:lines.append(f'| {r["case"]} | {r["input"]} | {r["channel"]} | {r["noise_fraction"]*100:g} | {r["repeats"]} | {r["mean_opd_rmse_nm"]:.3f} | {r["min_opd_rmse_nm"]:.3f}--{r["max_opd_rmse_nm"]:.3f} | {r["failed_fits_total"]} |')
    lines+=['','LP cameras were formed with coherent co/cross interference within each output polarization, not by averaging LCP/RCP intensity frames.',
            '', 'Only piston removed. No failed readouts excluded from phase error metrics. High image residual counts are recorded separately in results.json. The 0.03 image-residual flag comes from the noiseless quality screen and is commonly exceeded when 5% noise is deliberately added; this does not itself imply optimizer failure or incorrect spot identity.',
            '', '## Limits',*['- '+s for s in result['limitations']]]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('NOISE_AND_LP_RECOVERY_COMPLETE',flush=True)

if __name__=='__main__':main()
