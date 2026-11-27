"""Differential ideal-PSF template audit of 41 complete central apertures."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from psf_template_registration import register_template,overlap_weights
from fit_psf_pair import fit_pair
from diagnose_chip_orientation import crop
from test_template_registration import check
import sim_full_chip as chip

B=Path(__file__).parent;OUT=B/'template_audit';OUT.mkdir(exist_ok=True)

def main():
    tests=check();f=np.load(B/'orientation_audit/fine_fields.npz');camera=np.load(chip.OUT/'camera_tilt_0.npz')
    fa=f['axis_um'];ca=camera['camera_axis_um'];rows=[];refs=[];images={};integration_errors=[]
    for ch,centres in [('LCP',np.arange(-120,121,80)),('RCP',np.arange(-160,161,80))]:
        for cy in centres:
            for cx in centres:
                xs=abs(fa-cx)<20;ys=abs(fa-cy)<20;tx=fa[xs]-cx;ty=fa[ys]-cy
                template=f[ch+'_ideal'][np.ix_(ys,xs)]
                I,x,y=crop(camera[ch],ca,cx,cy)
                wx=overlap_weights(tx,x);wy=overlap_weights(ty,y)
                total=wy@f[ch+'_total'][np.ix_(ys,xs)]@wx.T
                err=float(np.max(abs(total-I/chip.PIXEL**2))/total.max());integration_errors.append(err)
                assert err<1e-4,err
                ideal=wy@template@wx.T
                control=register_template(template,tx,ty,ideal,x,y)
                assert abs(control['rotation_deg'])<.01 and max(abs(control['shift_x_um']),abs(control['shift_y_um']))<.01,control
                r,baseline,pred,res=register_template(template,tx,ty,I,x,y,True)
                ix=int(np.floor((cx+720)/80)) if ch=='LCP' else int(round(cx/80))
                iy=int(np.floor((cy+720)/80)) if ch=='LCP' else int(round(cy/80))
                nominal=float(np.rad2deg(chip.PATTERN[iy%2,ix%2]))
                ga=fit_pair(I,x,y);gi=fit_pair(ideal,x,y)
                diff=float((ga['angle_deg']-gi['angle_deg']+90)%180-90)
                r.update(channel=ch,centre_um=[int(cx),int(cy)],nominal_deg=nominal,
                         gaussian_nominal_error_deg=float((ga['angle_deg']-nominal+90)%180-90),
                         gaussian_ideal_nominal_error_deg=float((gi['angle_deg']-nominal+90)%180-90),
                         gaussian_differential_error_deg=diff)
                rows.append(r)
                if (ch,cx,cy) in [('LCP',40,40),('RCP',80,80)]:
                    for source,view in [('cross',wy@f[ch+'_cross'][np.ix_(ys,xs)]@wx.T),('total',total)]:
                        q=register_template(template,tx,ty,view,x,y);q.update(channel=ch,source=source);refs.append(q)
                    images[ch]=(I/I.max(),ideal/ideal.max(),pred,res,x,y)
                print(f'TEMPLATE {ch} ({cx},{cy}) rot={r["rotation_deg"]:.4f} deg rmse={r["normalized_rmse_after"]:.4f}',flush=True)
    summary=[]
    for ch in ['LCP','RCP']:
        rr=[r for r in rows if r['channel']==ch];rot=np.array([r['rotation_deg'] for r in rr])
        summary.append(dict(channel=ch,count=len(rr),converged=sum(r['converged'] for r in rr),
                            median_abs_differential_rotation_deg=float(np.median(abs(rot))),
                            p95_abs_differential_rotation_deg=float(np.percentile(abs(rot),95)),
                            max_abs_differential_rotation_deg=float(np.max(abs(rot))),
                            median_gaussian_nominal_error_deg=float(np.median([abs(r['gaussian_nominal_error_deg']) for r in rr])),
                            median_gaussian_ideal_error_deg=float(np.median([abs(r['gaussian_ideal_nominal_error_deg']) for r in rr])),
                            median_rmse_before=float(np.median([r['normalized_rmse_before'] for r in rr])),
                            median_rmse_after=float(np.median([r['normalized_rmse_after'] for r in rr]))))
    (OUT/'diagnostic_fits.json').write_text(json.dumps(rows,indent=2))
    failed=[r for r in rows if not r['converged'] or r['fit_at_rigid_bound']]
    if failed:print('FIT_FAILURES '+json.dumps(failed),flush=True)
    assert len(rows)==41 and not failed
    fig,axes=plt.subplots(2,4,figsize=(13,7),layout='constrained')
    for j,ch in enumerate(['LCP','RCP']):
        I,ideal,pred,res,x,y=images[ch];extent=[x[0]-.835,x[-1]+.835,y[0]-.835,y[-1]+.835]
        for k,(title,view) in enumerate([('Ideal template',ideal),('Library + leakage',I),('Registered template',pred),('Model - image',res)]):
            ax=axes[j,k];kw=dict(cmap='gray',vmin=0,vmax=1) if k<3 else dict(cmap='RdBu_r',vmin=-.1,vmax=.1)
            im=ax.imshow(view,origin='lower',extent=extent,interpolation='nearest',**kw)
            ax.set(title=f'{ch}: {title}',xlabel='x (um)',ylabel='y (um)')
            if k==3:fig.colorbar(im,ax=ax,label='Fraction of image peak')
    fig.suptitle('Differential PSF-template audit / same chip, 1.67 um pixels\nResiduals retain real shape mismatch; registration does not change the simulation')
    fig.savefig(OUT/'template_residuals.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for j,ch in enumerate(['LCP','RCP']):
        rr=[r for r in rows if r['channel']==ch];ax=axes[j]
        ax.scatter([r['gaussian_ideal_nominal_error_deg'] for r in rr],[r['gaussian_nominal_error_deg'] for r in rr],label='Gaussian: actual vs ideal')
        lo=min([r['gaussian_ideal_nominal_error_deg'] for r in rr]+[0])-.1;hi=max([r['gaussian_nominal_error_deg'] for r in rr]+[0])+.1
        ax.plot([lo,hi],[lo,hi],'k--',label='Equal measurement offset');ax.set(title=f'{ch}: {len(rr)} central apertures',xlabel='Gaussian angle of ideal PSF - target (deg)',ylabel='Gaussian angle of library PSF - target (deg)');ax.legend(fontsize=8)
    fig.suptitle('Much of the nominal angle offset also occurs in the ideal reconstructed array')
    fig.savefig(OUT/'ideal_vs_library_offsets.png',dpi=160);plt.close(fig)
    result=dict(status='PASS_DIFFERENTIAL_TEMPLATE_AUDIT',synthetic_controls=tests,central_apertures=summary,
                representative_pairs=[r for r in rows if (r['channel'],*r['centre_um']) in [('LCP',40,40),('RCP',80,80)]],
                leakage_controls=refs,max_camera_reintegration_relative_peak_error=float(max(integration_errors)),
                geometry_changed=False,simulation_changed=False,cpu_cores=4,
                interpretation='Rigid rotation is the best-fit image-domain difference from that same aperture in the ideal reconstructed full-chip array. Zero is defined relative to this template; it does not establish zero physical aberration or reproduce the paper chip.',
                limits=['Only 41 central complete apertures with cached fine fields, not the whole 613-aperture population.',
                        'Ideal and library models share reconstructed layout, scalar propagation and omitted package stack.',
                        'Registration allows intensity scale, background and translation; fitted rotation is not a pillar-rotation correction or wavefront tilt.',
                        'Synthetic controls are noiseless; no noise, raw experimental PSF or wavefront decoder is validated.'],
                hashes={str(p.relative_to(B)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [B/'psf_template_registration.py',B/'test_template_registration.py',B/'audit_psf_template.py',chip.OUT/'camera_tilt_0.npz',B/'orientation_audit/fine_fields.npz']})
    (OUT/'results.json').write_text(json.dumps(result,indent=2));(OUT/'all_central_apertures.json').write_text(json.dumps(rows,indent=2));(OUT/'cpu_runtime.json').write_text((B/'cpu4_runtime.json').read_text())
    lines=['# Differential non-Gaussian PSF-template audit','',
           'This audit fits the actual model camera images to the ideal scalar PSF from the same reconstructed array aperture, with finite pixel integration. It does not assume a Gaussian spot shape. Original geometry and simulated camera images are unchanged. Four CPU cores were enforced.',
           '',f'Independent analytic non-Gaussian controls: {tests["cases"]} cases, maximum angular error {tests["max_angle_error_deg"]:.5f} degrees. These controls use independent 8-point pixel quadrature; the registration uses bilinear fine-grid resampling and exact overlap weights.',
           '',f'Reintegrating cached fine intensities reproduces original camera pixels to {max(integration_errors):.3g} relative to the peak. Each ideal-template identity control has rotation and shift below 0.01 degrees/um.',
           '', '| Channel | Central apertures | Median absolute differential rotation | 95th percentile | Max |', '|---|---:|---:|---:|---:|']
    for r in summary:lines.append(f'| {r["channel"]} | {r["count"]} | {r["median_abs_differential_rotation_deg"]:.4f} deg | {r["p95_abs_differential_rotation_deg"]:.4f} deg | {r["max_abs_differential_rotation_deg"]:.4f} deg |')
    lines+=['','## Representative vertical pairs','', '| Channel | Nominal Gaussian offset | Ideal Gaussian offset | Template rotation | RMSE before | RMSE after |','|---|---:|---:|---:|---:|---:|']
    for r in result['representative_pairs']:lines.append(f'| {r["channel"]} | {r["gaussian_nominal_error_deg"]:.4f} deg | {r["gaussian_ideal_nominal_error_deg"]:.4f} deg | {r["rotation_deg"]:.4f} deg | {r["normalized_rmse_before"]:.4f} | {r["normalized_rmse_after"]:.4f} |')
    lines+=['','## Meaning and next action','',result['interpretation'],'',
            'Read rotation together with residual shape error. A small rigid differential rotation does not imply identical PSFs or focusing efficiency. Common errors in the ideal and library models cancel. Do not use a one-degree nominal Gaussian offset as a one-degree physical post correction.',
            '', 'Before geometry optimization, extend this differential check to edge apertures, test sample/FFT convergence of the residual observable, and quantify library phase/amplitude error versus the desired joint-channel pupil. Include package propagation once its parameters are established.',
            '',*['- '+s for s in result['limits']]]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('COMPLETE '+json.dumps(summary),flush=True)

if __name__=='__main__':main()
