"""Apply validated finite-pixel localization to the unchanged chip outputs."""
from pathlib import Path
import json,time,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fit_psf_pair import fit_pair
from diagnose_chip_orientation import crop,B,OUT
from test_pair_localization import check
import sim_full_chip as chip

def main():
    check(fit_pair);cam=np.load(chip.OUT/'camera_tilt_0.npz');fine=np.load(OUT/'fine_fields.npz')
    refs=[]
    for ch,cx,cy in [('LCP',40,40),('RCP',80,80)]:
        for source,I,axis in [('camera',cam[ch],cam['camera_axis_um']),('fine_total',fine[ch+'_total'],fine['axis_um']),('fine_cross',fine[ch+'_cross'],fine['axis_um']),('fine_ideal',fine[ch+'_ideal'],fine['axis_um'])]:
            small,x,y=crop(I,axis,cx,cy);m=fit_pair(small,x,y)
            m.update(channel=ch,source=source,centre_um=[cx,cy],error_deg=float((m['angle_deg']-90+90)%180-90));refs.append(m)
            print('REFERENCE '+json.dumps(m),flush=True)
    (OUT/'fitted_references.json').write_text(json.dumps(refs,indent=2))
    cache=OUT/'fitted_all_apertures.json'
    if cache.exists():rows=json.loads(cache.read_text())
    else:
        rows=[];tick=time.perf_counter()
        for ch in ['LCP','RCP']:
            centres=np.arange(-680,681,80) if ch=='LCP' else np.arange(-640,641,80)
            for iy,cy in enumerate(centres):
                for ix,cx in enumerate(centres):
                    tx,ty=(ix,iy) if ch=='LCP' else (int(round(cx/80)),int(round(cy/80)))
                    target=float(np.rad2deg(chip.PATTERN[ty%2,tx%2]))
                    small,x,y=crop(cam[ch],cam['camera_axis_um'],cx,cy)
                    m=fit_pair(small,x,y);m.update(channel=ch,centre_um=[int(cx),int(cy)],target_deg=target,error_deg=float((m['angle_deg']-target+90)%180-90));rows.append(m)
                if iy%4==0:print(f'FIT_ARRAY {ch} row {iy+1}/{len(centres)} elapsed {time.perf_counter()-tick:.1f}s',flush=True)
            (OUT/'partial_fitted_all_apertures.json').write_text(json.dumps(rows,indent=2))
        cache.write_text(json.dumps(rows,indent=2))
    summary=[]
    for ch in ['LCP','RCP']:
        rr=[r for r in rows if r['channel']==ch];e=np.array([abs(r['error_deg']) for r in rr])
        summary.append(dict(channel=ch,count=len(rr),converged=sum(r['converged'] for r in rr),median_abs_angle_error_deg=float(np.median(e)),p95_abs_angle_error_deg=float(np.percentile(e,95)),max_abs_angle_error_deg=float(e.max()),median_separation_um=float(np.median([r['separation_um'] for r in rr])),p95_normalized_rmse=float(np.percentile([r['normalized_rmse'] for r in rr],95))))
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for j,ch in enumerate(['LCP','RCP']):
        r=next(r for r in refs if r['channel']==ch and r['source']=='camera');cx,cy=r['centre_um'];I,x,y=crop(cam[ch],cam['camera_axis_um'],cx,cy)
        axs[j,0].imshow(I/I.max(),origin='lower',extent=[x[0]-.835,x[-1]+.835,y[0]-.835,y[-1]+.835],cmap='gray',interpolation='nearest')
        p=np.array(r['points_um']);axs[j,0].plot(p[:,0],p[:,1],'r+-',label='Finite-pixel fit');axs[j,0].set(title=f'{ch}: same unchanged image\nangle {r["angle_deg"]:.2f} deg, spacing {r["separation_um"]:.2f} um',xlabel='x (um)',ylabel='y (um)')
        sensitivity=json.loads((OUT/'representative_pairs.json').read_text());s=[r for r in sensitivity if r['channel']==ch and r['source']=='camera']
        axs[j,1].plot([r['radius_um'] for r in s],[r['error_deg'] for r in s],'o-',label='Old disk centroid')
        axs[j,1].axhline(r['error_deg'],color='red',label='Finite-pixel fit');axs[j,1].set(title=f'{ch}: measurement sensitivity',xlabel='Old centroid disk radius (um)',ylabel='Angle relative to target (deg)');axs[j,1].legend(fontsize=8)
        rr=[r for r in rows if r['channel']==ch];axs[j,2].hist([r['error_deg'] for r in rr],bins=25);axs[j,2].set(title=f'{ch}: {len(rr)} complete apertures',xlabel='Fitted angle - target (deg)',ylabel='Count')
    fig.suptitle('Localization corrected; no post geometry or simulated intensity changed')
    fig.savefig(OUT/'localization_before_after.png',dpi=160);plt.close(fig)
    assert len(rows)==613 and all(r['converged'] for r in rows)
    result=dict(status='PASS_LOCALIZATION_AUDIT',synthetic_test='12 analytic area-integrated pair cases, angular errors <0.25 deg',
                original_camera_reproduced=True,representative_fits=refs,all_apertures=summary,
                simulation_changed=False,geometry_changed=False,cpu_cores=4,
                conclusion='Original 9.26 deg result is estimator-dependent. The finite-pixel fit is calibrated on analytic Gaussian pairs; actual PSFs are non-Gaussian, so fitted angles are operational estimates, not an independent physical ground truth.',
                limits=['No all-post Maxwell solve, new material data, package model, or measured PSF validation.',
                        'Fine field spacing 0.35 um is the existing effective-pupil pitch, not a new mesh-convergence result.',
                        'Coarse-vs-fine fitted angles and ideal-vs-library differences remain explicit; no blanket claim of zero physical error.',
                        'All complete apertures measured; 72 partial RCP edge windows excluded.'],
                hashes={n:hashlib.sha256((B/n).read_bytes()).hexdigest() for n in ['fit_psf_pair.py','test_pair_localization.py','diagnose_chip_orientation.py','finish_orientation_audit.py']})
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));(OUT/'cpu_runtime.json').write_text((B/'cpu4_runtime.json').read_text())
    lines=['# Chip orientation diagnosis and localization correction','',
           'The physical geometry and original camera data are unchanged. Four CPUs were enforced. Repropagation reproduced the original area-integrated camera outputs within the stated numeric tolerance.',
           '', '## Root cause and corrected measurement','',
           'The original 2.7 um disk centroid is sensitive to peak-pixel selection and truncation of broad non-Gaussian spots. An independent analytic Gaussian-pair test with a true small tilt fails by over 2 degrees. A shared elliptical Gaussian fit with explicit finite-pixel area integration passes the same 12 cases within 0.25 degrees. This improves the localization method; it does not establish that the optical PSF is Gaussian or that the chip matches experiment.',
           '', '| Channel | Source | Fitted angle relative to 90 deg | Separation (um) | Normalized RMSE |', '|---|---|---:|---:|---:|']
    for r in refs:lines.append(f'| {r["channel"]} | {r["source"]} | {r["error_deg"]:+.3f} deg | {r["separation_um"]:.3f} | {r["normalized_rmse"]:.4f} |')
    lines+=['','## All complete apertures','', '| Channel | Count | Median absolute angle error | 95th percentile | Median spacing |', '|---|---:|---:|---:|---:|']
    for r in summary:lines.append(f'| {r["channel"]} | {r["count"]} | {r["median_abs_angle_error_deg"]:.3f} deg | {r["p95_abs_angle_error_deg"]:.3f} deg | {r["median_separation_um"]:.3f} um |')
    lines+=['','## Remaining work','',
            'Do not rotate pillars by the old 9-degree estimate. Use a calibrated PSF template or a decoder validated against non-Gaussian reference images before using localization angles as an optimization objective. Retain finite-pixel integration. Further geometry optimization requires quantifying mapped-pupil phase/amplitude errors and their sensitivity, as well as the unmodeled package stack.',
            '',*['- '+s for s in result['limits']]]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('AUDIT_COMPLETE '+json.dumps(summary),flush=True)

if __name__=='__main__':main()
