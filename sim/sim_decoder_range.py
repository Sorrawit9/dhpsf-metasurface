"""Discrete +/-9.4 deg common-tilt sweep with a truth-independent LP decoder."""
from pathlib import Path
import json,time,gc,hashlib
import numpy as np
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim_full_chip as chip
from audit_whole_lens_efficiency import asm_transfer
from finish_leakage_design import propagate
from sim_wavefront_recovery import SOURCE
from wide_angle_decoder import decode_frame

OUT=Path(__file__).parent/'decoder_range_20261015'
PROBES=[(a,0.) for a in [0.,9.4,-9.4,8.,-8.,6.,-6.,4.,-4.,2.,-2.]]
PROBES += [(a,az) for az in [90.,45.,135.] for a in [9.4,-9.4]]
CRITERIA=dict(max_angular_error_deg=.2,min_success_fraction=.99,max_competing_peak_ratio=.95,
              search_bound_um=90.,local_residual_bound_um=5.,noise='none')

def probe_id(angle,az):return f'tilt{angle:g}_az{az:g}'

def acquire(angle,az,optics):
    path=OUT/(probe_id(angle,az)+'_camera.npz')
    if path.exists():return path
    if az==0 and angle in [0.,9.4]:
        old=np.load(SOURCE/f'camera_tilt_{angle:g}.npz')
        np.savez_compressed(path,LP=old['LP'],camera_axis_um=old['camera_axis_um'])
        return path
    if not optics:
        g=np.load(SOURCE/'effective_chip_pupil.npz')
        optics.update(axis=g['axis_um'],c=g['cross_coefficient'],a=g['co_coefficient'],theta=g['rotation_rad'],
                      H=asm_transfer(chip.N,chip.PITCH*1e-6))
    axis=optics['axis'];ax=np.deg2rad(az);s=np.sin(np.deg2rad(angle))
    phase=(2*np.pi/chip.WL)*s*(np.cos(ax)*axis[None,:]+np.sin(ax)*axis[:,None])
    ramp=np.exp(1j*phase).astype(np.complex64);del phase
    co=propagate(optics['a']*ramp,optics['H']);lp=np.zeros(optics['H'].shape,np.float32)
    for hand in [1,-1]:
        pupil=(optics['c']*np.exp(hand*2j*optics['theta'])*ramp).astype(np.complex64)
        cross=propagate(pupil,optics['H']);del pupil
        lp+=.5*np.abs(co+cross)**2;del cross;gc.collect()
    camera=chip.camera_integrate(lp);assert np.isfinite(camera).all() and camera.min()>=0
    ca=(np.arange(chip.CAM_N)-(chip.CAM_N-1)/2)*chip.PIXEL
    np.savez_compressed(path,LP=camera,camera_axis_um=ca)
    del ramp,co,lp;gc.collect();print('RANGE_FORWARD '+probe_id(angle,az),flush=True)
    return path

def score(decoded,angle,az):
    azimuth=np.deg2rad(az);rad=np.deg2rad(angle)
    truth=np.array([np.sin(rad)*np.cos(azimuth),np.sin(rad)*np.sin(azimuth),np.cos(rad)])
    channels=[]
    for ch in ['LCP','RCP']:
        rows=[r for r in decoded['apertures'] if r['channel']==ch]
        direction=np.array([r['recovered_direction'] for r in rows]);z=np.sqrt(np.maximum(0,1-np.sum(direction**2,axis=1)))
        vectors=np.column_stack([direction,z]);errors=np.rad2deg(np.arccos(np.clip(vectors@truth,-1,1)))
        usable=np.array([r['converged'] and not r['at_bound'] for r in rows])
        success=usable&(errors<=CRITERIA['max_angular_error_deg'])
        mean=vectors.mean(axis=0);mean/=np.linalg.norm(mean)
        recovered=np.rad2deg(np.arctan2(mean[0]*np.cos(azimuth)+mean[1]*np.sin(azimuth),mean[2]))
        for row,error,ok in zip(rows,errors,success):row.update(angular_error_deg=float(error),success=bool(ok))
        channels.append(dict(channel=ch,apertures=len(rows),recovered_signed_angle_deg=float(recovered),
            mean_angular_error_deg=float(np.mean(errors)),p95_angular_error_deg=float(np.percentile(errors,95)),
            max_angular_error_deg=float(errors.max()),success_fraction=float(success.mean()),
            failed_or_bound_fits=int(np.sum(~usable)),median_image_fit_rmse=float(np.median([r['rmse'] for r in rows]))))
    reg=decoded['global_registration']
    unique=not reg['at_bound'] and reg['competing_peak_ratio']<=CRITERIA['max_competing_peak_ratio']
    passed=unique and all(r['success_fraction']>=CRITERIA['min_success_fraction'] for r in channels)
    return dict(input_signed_angle_deg=angle,azimuth_deg=az,passed=bool(passed),unique_global_registration=bool(unique),
                global_registration=reg,channels=channels)

def main():
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    cpu=psutil.Process().cpu_affinity();assert len(cpu)==4
    (OUT/'cpu_runtime.json').write_text(json.dumps(dict(allowed_cpu_ids=cpu,pid=psutil.Process().pid),indent=2))
    manifest=dict(criteria=CRITERIA,probes=PROBES,
        decoder='No input angles passed to decoder. Whole-frame LP registration with finite borders, then local template shifts at calibrated layout centres.',
        scope='Uniform plane-wave tilt, common wavefront in both spin channels, noiseless coherent LP exposure.',
        limitations=['Normal-incidence Jones responses fixed; this does not validate physical angle-dependent post transmission or whole-chip Maxwell.',
                     'Known finite-array calibration and common global tilt are used; this does not validate blind PSF classification or independent slopes per aperture.',
                     'Finite borders help disambiguate periodic shifts; results need not apply to a cropped interior-only image.',
                     'Only declared discrete angles/azimuths tested. No assertion of all intermediate angles, arbitrary wavefronts, noise robustness or experimental +/-9.4 deg operation.',
                     'No glass/adhesive stack, measured material dispersion or fabrication errors.'])
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    flat=np.load(SOURCE/'camera_tilt_0.npz');reference=flat['LP'];axis=flat['camera_axis_um']
    optics={};results=[]
    for angle,az in PROBES:
        name=probe_id(angle,az);ready=OUT/(name+'_result.json')
        if ready.exists():results.append(json.loads(ready.read_text()));continue
        path=acquire(angle,az,optics);image=np.load(path)['LP']
        # Truth is only available to score(), after image-based decoding finishes.
        decoded=decode_frame(reference,image,axis)
        result=score(decoded,angle,az)
        (OUT/(name+'_readout.json')).write_text(json.dumps(decoded,indent=2))
        ready.write_text(json.dumps(result,indent=2));results.append(result)
        (OUT/'progress.json').write_text(json.dumps(dict(completed=len(results),total=len(PROBES),latest=result),indent=2))
        print('RANGE_DECODE '+json.dumps(result),flush=True)
    optics.clear();gc.collect()
    allpass=all(r['passed'] for r in results)
    final=dict(status='PASS_ALL_DECLARED_PROBES' if allpass else 'FAIL_SOME_DECLARED_PROBES',
               criteria=CRITERIA,results=results,elapsed_seconds_this_invocation=time.perf_counter()-start,
               physical_angle_response_validated=False,limitations=manifest['limitations'])
    (OUT/'results.json').write_text(json.dumps(final,indent=2))
    lines=['# Discrete wide-angle decoder test','',final['status'],'',manifest['scope'],'',manifest['decoder'],'',
        'Predeclared success: >=99% of complete apertures in EACH channel have converged, unbounded local fits and <=0.2 deg 3D direction error; competing global correlation peak / main peak <=0.95.',
        '', '| Input tilt | Azimuth | LCP recovered | RCP recovered | LCP success | RCP success | Competing peak | Pass |',
        '|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in sorted(results,key=lambda r:(r['azimuth_deg'],r['input_signed_angle_deg'])):
        l,rr=r['channels'];lines.append(f'| {r["input_signed_angle_deg"]:g} | {r["azimuth_deg"]:g} | {l["recovered_signed_angle_deg"]:.4f} | {rr["recovered_signed_angle_deg"]:.4f} | {100*l["success_fraction"]:.2f}% | {100*rr["success_fraction"]:.2f}% | {r["global_registration"]["competing_peak_ratio"]:.4f} | {r["passed"]} |')
    lines+=['','## Limits',*['- '+s for s in manifest['limitations']]]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ch,style in [('LCP','o-'),('RCP','s--')]:
        r=sorted([r for r in results if r['azimuth_deg']==0],key=lambda r:r['input_signed_angle_deg'])
        c=[next(k for k in v['channels'] if k['channel']==ch) for v in r]
        axes[0].plot([v['input_signed_angle_deg'] for v in r],[v['recovered_signed_angle_deg'] for v in c],style,label=ch)
        axes[1].plot([v['input_signed_angle_deg'] for v in r],[100*v['success_fraction'] for v in c],style,label=ch)
    axes[0].plot([-9.4,9.4],[-9.4,9.4],'k:',label='Ideal');axes[0].set(xlabel='Input tilt (deg)',ylabel='Decoded tilt (deg)',title='Uniform x tilt / coherent LP')
    axes[1].axhline(99,color='k',linestyle=':');axes[1].set(xlabel='Input tilt (deg)',ylabel='Successful apertures (%)',ylim=[0,102],title='Local fit + direction error <=0.2 deg')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.suptitle(final['status']+' / effective-pupil model, fixed normal-incidence Jones')
    fig.savefig(OUT/'range_summary.png',dpi=160);plt.close(fig)
    print('RANGE_SWEEP_FINISHED '+final['status'],flush=True)

if __name__=='__main__':main()
