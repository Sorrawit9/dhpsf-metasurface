"""Compare intact publication figures with existing v2 camera data; no new FDTD."""
from pathlib import Path
import json, hashlib
import numpy as np
from scipy.ndimage import maximum_filter, map_coordinates
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import sim_full_chip as chip
from fit_psf_pair import fit_pair

B=Path(__file__).parent
OUT=B/'paper_comparison'
DATA=B/'full_chip_sim_v2'
TH=FontProperties(fname='C:/Windows/Fonts/tahoma.ttf')
URL='https://www.nature.com/articles/s41467-026-72887-7'

def measure(I, x, y, legacy=False):
    """Localize using finite-pixel Gaussian pair fit; retain legacy on request.

    Background is a local pedestal, estimated by the 20th percentile.
    Width is a sampled perpendicular line FWHM; not a deconvolved spot size.
    """
    X,Y=np.meshgrid(x,y)
    pedestal=float(np.percentile(I,20))
    W=np.maximum(I-pedestal,0)
    peaks=np.argwhere((W==maximum_filter(W,size=3)) & (W>.2*W.max()))
    peaks=sorted(peaks,key=lambda p:W[tuple(p)],reverse=True)
    chosen=[]
    for p in peaks:
        pos=np.array([x[p[1]],y[p[0]]])
        if not chosen or np.linalg.norm(pos-chosen[0])>=3:
            chosen.append(pos)
        if len(chosen)==2:break
    if len(chosen)!=2:raise ValueError('Two resolved peaks not found')
    refined=[]
    for p in chosen:
        mask=(X-p[0])**2+(Y-p[1])**2<=2.7**2
        mass=W*mask
        refined.append(np.array([(mass*X).sum(),(mass*Y).sum()])/mass.sum())
    fit=None
    if not legacy:
        fit=fit_pair(I,x,y)
        if not fit['converged']:raise ValueError('Pair localization did not converge')
        refined=[np.array(p) for p in fit['points_um']]
    a,b=refined; delta=b-a
    angle=float(np.degrees(np.arctan2(delta[1],delta[0]))%180)
    normal=np.array([-delta[1],delta[0]])/np.linalg.norm(delta)
    s=np.linspace(-6,6,1201); widths=[]
    for p in refined:
        q=p[:,None]+normal[:,None]*s
        profile=map_coordinates(W,[(q[1]-y[0])/(y[1]-y[0]),(q[0]-x[0])/(x[1]-x[0])],order=1,mode='nearest')
        k=int(np.argmax(profile)); half=profile[k]/2
        left=np.where(profile[:k]<=half)[0];right=np.where(profile[k+1:]<=half)[0]
        if left.size and right.size:
            l=left[-1];r=k+1+right[0]
            lo=np.interp(half,profile[l:l+2],s[l:l+2])
            hi=np.interp(half,profile[r-1:r+1][::-1],s[r-1:r+1][::-1])
            widths.append(float(hi-lo))
    union=np.zeros(I.shape,bool)
    for p in refined:union|=(X-p[0])**2+(Y-p[1])**2<=3**2
    return dict(separation_um=float(np.linalg.norm(delta)),angle_deg=angle,
                peak_centroids_local_um=[a.tolist(),b.tolist()],
                perpendicular_fwhm_um=widths,
                localization_method='legacy_disk_centroid' if legacy else 'finite_pixel_elliptical_gaussian_pair_fit',
                localization_fit_rmse=None if fit is None else fit['normalized_rmse'],
                fraction_outside_two_3um_disks_in_30um_window=float(I[~union].sum()/I.sum()),
                width_note='Linear interpolation of 1.67 um camera samples; sampling limited, includes pixel integration.')

def verify_tracker():
    a=np.arange(-15,15.001,.25);X,Y=np.meshgrid(a,a)
    for angle in [0,45,90,135]:
        u=X*np.cos(np.deg2rad(angle))+Y*np.sin(np.deg2rad(angle))
        v=-X*np.sin(np.deg2rad(angle))+Y*np.cos(np.deg2rad(angle))
        I=np.exp(-((u-4)**2+v*v)/2)+np.exp(-((u+4)**2+v*v)/2)
        m=measure(I,a,a)
        assert abs(m['separation_um']-8)<.03,m
        assert abs((m['angle_deg']-angle+90)%180-90)<.1,m
        assert max(abs(w-2*np.sqrt(2*np.log(2))) for w in m['perpendicular_fwhm_um'])<.04,m

def camera_plot(ax,camera,ch,cx,cy,half,title):
    axis=camera['camera_axis_um'];rx=abs(axis-cx)<half;ry=abs(axis-cy)<half
    x=axis[rx]-cx;y=axis[ry]-cy;I=camera[ch][np.ix_(ry,rx)]
    ax.imshow(I/I.max(),origin='lower',cmap='gray',vmin=0,vmax=1,interpolation='nearest',
              extent=[x[0]-.835,x[-1]+.835,y[0]-.835,y[-1]+.835])
    ax.set(xlim=(-half,half),ylim=(-half,half),title=title,xlabel='x (um)',ylabel='y (um)')
    bar=20 if half>20 else 5
    ax.plot([half-bar-3,half-3],[-half+4]*2,color='white',lw=2)
    ax.text(half-bar/2-3,-half+6,f'{bar} um',color='white',ha='center',fontsize=8)
    return I,x,y

def main():
    verify_tracker();OUT.mkdir(exist_ok=True)
    camera=np.load(DATA/'camera_tilt_0.npz')
    metrics={}
    for ch,cx,cy,ref in [('LCP',40,40,7.9),('RCP',80,80,15.4)]:
        axis=camera['camera_axis_um'];rx=abs(axis-cx)<15;ry=abs(axis-cy)<15
        m=measure(camera[ch][np.ix_(ry,rx)],axis[rx]-cx,axis[ry]-cy)
        m.update(centre_um=[cx,cy],paper_ideal_reference_separation_um=ref,
                 relative_difference_percent=100*(m['separation_um']/ref-1),
                 nominal_orientation_deg=90,
                 orientation_difference_from_our_target_deg=float((m['angle_deg']-90+90)%180-90))
        metrics[ch]=m
    # Left: complete, unaltered publication Figure 2. Right: independently plotted model.
    fig=plt.figure(figsize=(15,9),layout='constrained')
    outer=fig.add_gridspec(1,2,width_ratios=[1,1.05])
    left=fig.add_subplot(outer[0,0]);left.imshow(Image.open(OUT/'paper_fig2.webp'));left.axis('off')
    left.set_title('ของผู้วิจัย — Figure 2 ต้นฉบับ',fontproperties=TH,fontsize=16)
    right=outer[0,1].subgridspec(3,2,height_ratios=[1,1,.65])
    for j,ch in enumerate(['LCP','RCP']):
        center=0 if ch=='LCP' else 40
        camera_plot(fig.add_subplot(right[0,j]),camera,ch,center,center,53.3,f'OUR MODEL: {ch} array')
        cx,cy=metrics[ch]['centre_um']
        camera_plot(fig.add_subplot(right[1,j]),camera,ch,cx,cy,15,
                    f'OUR MODEL: {ch} pair\nseparation {metrics[ch]["separation_um"]:.2f} um')
    note=fig.add_subplot(right[2,:]);note.axis('off')
    note.text(0,1,'ของเรา — ผลจำลองที่ระยะ 470 µm',fontproperties=TH,fontsize=15,va='top')
    note.text(0,.74,'Left original: a,b = experiment; c,d = paper scalar simulation.\n'
              'Right: Jones-library + angular spectrum, 1.67 um camera pixels.\n'
              'Arrays shown over 106.6 um; pairs shown over 30 um.\n'
              'Each model panel normalized separately; brightness is not efficiency.\n'
              'Source: Chu et al., Nature Communications 17, 6347 (2026).\n'
              'doi:10.1038/s41467-026-72887-7 | Original Fig.2 intact.',va='top',fontsize=10,linespacing=1.4)
    fig.suptitle('PSF comparison: publication | reconstructed optical model',fontsize=18)
    fig.savefig(OUT/'paper_vs_ours_psf.png',dpi=160);plt.close(fig)
    # Complete original Figure 1 is retained, with model phase plots separately.
    fig=plt.figure(figsize=(14,8),layout='constrained');g=fig.add_gridspec(1,2,width_ratios=[1.1,1])
    ax=fig.add_subplot(g[0,0]);ax.imshow(Image.open(OUT/'paper_fig1.webp'));ax.axis('off')
    ax.set_title('ของผู้วิจัย — Figure 1 ต้นฉบับ',fontproperties=TH,fontsize=16)
    r=g[0,1].subgridspec(2,1);axis=(np.arange(512)+.5)*160/512-80
    for j,ch in enumerate(['LCP','RCP']):
        ax=fig.add_subplot(r[j,0]);p=np.remainder(chip.channel_phase(axis,ch,slice(None)),2*np.pi)
        im=ax.imshow(p,origin='lower',extent=[-80,80,-80,80],cmap='viridis',vmin=0,vmax=2*np.pi)
        ax.set(title=f'OUR TARGET PHASE: {ch} / 160 x 160 um',xlabel='x (um)',ylabel='y (um)')
        fig.colorbar(im,ax=ax,label='radians',ticks=[0,np.pi,2*np.pi])
    fig.suptitle('Phase comparison: original Fig.1d/e | our Eq.1 reconstruction',fontsize=17)
    fig.supxlabel('Source: Chu et al. (2026), doi:10.1038/s41467-026-72887-7. Original Fig.1 intact; our model shown separately.',fontsize=9)
    fig.savefig(OUT/'paper_vs_ours_phase.png',dpi=160);plt.close(fig)
    result=dict(channels=metrics,paper_reference_type='Ideal scalar phase-only results from Supplementary Note, p.4; not measured chip PSF separations.',
                camera_pixel_um=1.67,tracker_self_checks='PASS: synthetic double Gaussians at four orientations, separation and FWHM',
                limitations=['Single representative vertical pair per channel, not an all-aperture distribution.',
                             'No raw paper PSF data: no quantitative measured FWHM/background comparison.',
                             'Our widths and fitted separations depend on camera sampling and the localization model; Gaussian fit residuals remain nonzero.',
                             'Outside-disk fraction is a local image-shape diagnostic, not whole-lens focusing efficiency.',
                             'Original GDS, author Jones library and cover-glass/adhesive propagation are not reproduced.'],
                sources=dict(article=URL,supplementary_local=str(B.parent/'supplementary.txt')),
                original_image_sha256={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in ['paper_fig1.webp','paper_fig2.webp']})
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    rows=['# Publication versus our reconstructed chip model','',f'Source: {URL}',
          '', 'The left sides of both comparison figures reproduce complete original figures. The right sides are our model. No paper image pixels are used as simulation data.',
          '', '| Channel | Paper ideal spacing (um) | Our camera spacing (um) | Difference | Our angle |',
          '|---|---:|---:|---:|---:|']
    for ch,m in metrics.items():
        rows.append(f'| {ch} | {m["paper_ideal_reference_separation_um"]:.1f} | {m["separation_um"]:.2f} | {m["relative_difference_percent"]:+.1f}% | {m["angle_deg"]:.1f} deg |')
    rows+=['','## Interpretation','',
           'The model reproduces paired spots and the shorter LCP versus longer RCP separation qualitatively. These comparisons do not establish experimental replication. The paper reference values are ideal design results, whereas our values are from a finite, jointly mapped Jones-library chip sampled into camera pixels.',
           '', f'The selected LCP pair is tilted {metrics["LCP"]["orientation_difference_from_our_target_deg"]:.2f} degrees from its nominal vertical target; the RCP difference is {metrics["RCP"]["orientation_difference_from_our_target_deg"]:.2f} degrees. These now use a finite-pixel Gaussian pair fit tested against analytic integrated spots. The old 9.26-degree LCP disk-centroid estimate was strongly estimator-dependent. See ../orientation_audit/REPORT.md for ideal, mapped, leakage and all-aperture controls. No measured paper angle or width is inferred from this rendered figure.',
           '', 'Differences can arise from the reconstructed phase-window boundaries and relative phase, the sparse assumed-material library, package propagation, and camera sampling. Plot color and zoom explain appearance but cannot explain numerical disagreements.',
           '', 'All 613 complete apertures are now checked in ../orientation_audit/. Remaining work: PSF-template localization on non-Gaussian reference images and sensitivity to the cover-glass/adhesive stack. Original Jones/GDS/raw PSF data are required for direct experimental validation.',
           '', '## Measurement definitions and limits','',
           'Peak positions: shared elliptical Gaussian pair fit with 3x3 Gauss-Legendre quadrature for finite pixels. This is a localization estimator; actual non-Gaussian shape remains in the fit residual. Width: perpendicular line FWHM with linear interpolation of integrated 1.67 um camera pixels at fitted centroids. Background diagnostic: energy outside two 3 um radius disks within the 30x30 um crop. This fraction is not efficiency.',
           '',*['- '+s for s in result['limitations']],
           '', 'Publication images: Chu et al. (2026), Figures 1 and 2, CC BY-NC-ND 4.0, retained intact. Model plots and analysis are separate.']
    (OUT/'REPORT.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    assert all(3<m['separation_um']<25 and len(m['perpendicular_fwhm_um'])==2 for m in metrics.values())
    for name in ['paper_vs_ours_psf.png','paper_vs_ours_phase.png']:
        with Image.open(OUT/name) as im:im.verify()
    (OUT/'cpu_runtime.json').write_text((B/'cpu4_runtime.json').read_text(),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
