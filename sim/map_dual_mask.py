"""Map two circular phase targets to periodic-cell Jones responses.

Local periodic approximation followed by scalar Fresnel propagation. This is
not a full-aperture Maxwell simulation. Both cross and co polarization are
included, with a unit-power incident wave and a common bare-interface gauge.
"""
from pathlib import Path
import json
import csv
import numpy as np
from scipy.ndimage import label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
from phase_library import load_library, coverage

BASE=Path(__file__).parent
OUT=BASE/'mapped_dhpsf'
OUT.mkdir(exist_ok=True)
WL=532e-9; F=470e-6; DX=350e-9; N=2048

def choose(phi_l,phi_r,coeff):
    # u=2 theta. Maximize Re[c exp(iu-i phiL)+c exp(-iu-i phiR)].
    b=coeff[:,None]*np.exp(-1j*phi_l)[None,:]+coeff.conj()[:,None]*np.exp(1j*phi_r)[None,:]
    cost=2+2*abs(coeff[:,None])**2-2*abs(b)
    idx=np.argmin(cost,axis=0)
    u=-np.angle(b[idx,np.arange(len(phi_l))])
    return idx,u/2

def verify_mapping():
    rng=np.random.default_rng(4)
    pl,pr=rng.uniform(-np.pi,np.pi,(2,20))
    coeff=.8*np.exp(1j*(pl+pr)/2)
    for i in range(20):
        idx,theta=choose(pl[i:i+1],pr[i:i+1],coeff[i:i+1])
        assert abs(np.angle(coeff[i]*np.exp(2j*theta[0]-1j*pl[i])))<1e-12
        assert abs(np.angle(coeff[i]*np.exp(-2j*theta[0]-1j*pr[i])))<1e-12
    c=np.array([.9*np.exp(.3j),.7*np.exp(-1j)])
    idx,theta=choose(pl,pr,c)
    mapped=abs(c[idx]*np.exp(2j*theta)-np.exp(1j*pl))**2+abs(c[idx]*np.exp(-2j*theta)-np.exp(1j*pr))**2
    grid=np.linspace(-np.pi/2,np.pi/2,10001)
    for i in range(20):
        brute=min(np.min(abs(z*np.exp(2j*grid)-np.exp(1j*pl[i]))**2+abs(z*np.exp(-2j*grid)-np.exp(1j*pr[i]))**2) for z in c)
        assert mapped[i]<=brute+1e-9

def field_psf(pupil,quad):
    canvas=np.zeros((N,N),dtype=complex)
    ny,nx=pupil.shape
    canvas[N//2-ny//2:N//2-ny//2+ny,N//2-nx//2:N//2-nx//2+nx]=pupil*quad
    amp=np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(canvas)))/N
    assert np.isclose(np.sum(abs(amp)**2),np.sum(abs(pupil)**2),rtol=1e-12)
    return abs(amp)**2

def lobes(I,axis):
    regions,_=label(I>=.05*I.max())
    energy=np.bincount(regions.ravel(),weights=I.ravel());energy[0]=0
    ids=np.argsort(energy)[-2:]
    centers=[]
    for k in ids:
        iy,ix=np.where(regions==k)
        centers.append([axis[ix].mean(),axis[iy].mean()])
    return np.isin(regions,ids),float(np.linalg.norm(np.subtract(*centers))*1e6)

def main():
    verify_mapping()
    allrows=load_library()
    rows=[r for r in allrows if r['accepted'] and r['cross_power']>=.3]
    c=np.array([complex(r['c_real'],r['c_imag']) for r in rows])
    a=np.array([complex(r['a_real'],r['a_imag']) for r in rows])
    targets=[np.load(BASE/'ideal_dhpsf'/f'{ch}_target_phase.npz') for ch in ['LCP','RCP']]
    mask=targets[0]['aperture']; assert np.array_equal(mask,targets[1]['aperture'])
    phases=[t['phase_rad'][mask] for t in targets]
    idx,theta=choose(*phases,c)
    cc=c[idx];aa=a[idx]
    xx,yy=np.meshgrid(targets[0]['x_m'],targets[0]['y_m'])
    quad=np.exp(1j*np.pi*(xx*xx+yy*yy)/(WL*F))
    axis=np.fft.fftshift(np.fft.fftfreq(N,DX))*WL*F
    crop=abs(axis)<24e-6
    fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained')
    metrics=[]
    for j,ch in enumerate(['LCP','RCP']):
        actual=cc*np.exp((1 if j==0 else -1)*2j*theta)
        pupil=np.zeros(mask.shape,complex);pupil[mask]=actual
        leak=np.zeros(mask.shape,complex);leak[mask]=aa
        ideal=mask*np.exp(1j*targets[j]['phase_rad'])
        II=field_psf(ideal,quad);IC=field_psf(pupil,quad);IA=field_psf(leak,quad)
        region,sep=lobes(II,axis)
        ownregion,ownsep=lobes(IC,axis)
        phaseerr=np.angle(actual*np.exp(-1j*phases[j]))
        metrics.append(dict(channel=ch,phase_rms_deg=float(np.rad2deg(np.sqrt(np.mean(phaseerr**2)))),
                            cross_transmitted_fraction=float(IC.sum()/mask.sum()),
                            co_transmitted_fraction=float(IA.sum()/mask.sum()),
                            main_lobe_efficiency_fixed_ideal_regions=float(IC[region].sum()/mask.sum()),
                            main_lobe_efficiency_own_5pct_regions=float(IC[ownregion].sum()/mask.sum()),
                            mapped_lobe_separation_um=ownsep,ideal_lobe_separation_um=sep))
        for k,(I,title) in enumerate([(II,'Ideal phase'),(IC,'Mapped cross polarization'),(IC+IA,'Mapped without polarization filter')]):
            ax=axes[j,k]
            ax.imshow((I/II.max())[np.ix_(crop,crop)],origin='lower',extent=[axis[crop][0]*1e6,axis[crop][-1]*1e6]*2,cmap='magma',vmin=0,vmax=1)
            ax.set(title=f'{ch}: {title}',xlabel='x (µm)',ylabel='y (µm)')
    fig.suptitle('Periodic-cell Jones library → dual DH-PSF (local approximation)',fontsize=14)
    fig.savefig(OUT/'mapped_psf.png',dpi=150)
    # Geometry is a simulation-derived draft; no fabrication-ready GDS implied.
    rotation_deg=np.remainder(np.rad2deg(theta),180.)
    # Tiny negative angles can round to exactly 180 after modulo arithmetic.
    rotation_deg[rotation_deg>=180.]=0.
    with (OUT/'pillar_layout.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['x_um','y_um','width_nm','length_nm','rotation_deg','library_id'])
        for x,y,k,t in zip(xx[mask]*1e6,yy[mask]*1e6,idx,rotation_deg):
            writer.writerow([float(x),float(y),rows[k]['width_nm'],rows[k]['length_nm'],float(t),int(k)])
    np.savez_compressed(OUT/'mapped_geometry.npz',x_m=targets[0]['x_m'],y_m=targets[0]['y_m'],aperture=mask,
                        library_id=idx,rotation_rad=theta,cross_coefficient=cc,co_coefficient=aa)
    counts=np.bincount(idx,minlength=len(rows))
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    ax=axes[0]
    ax.scatter([r['phase_mod_pi_deg'] for r in rows],[100*r['cross_power'] for r in rows],s=50)
    ax.set(xlabel='Cross phase modulo 180°',ylabel='Cross-polarized power (%)',xlim=(0,180),ylim=(0,100),title='Energy-accepted library')
    ax.grid(alpha=.2)
    width=np.full(mask.shape,np.nan);width[mask]=[rows[k]['width_nm'] for k in idx]
    image=axes[1].imshow(width,origin='lower',extent=[xx.min()*1e6,xx.max()*1e6,yy.min()*1e6,yy.max()*1e6],cmap='viridis')
    axes[1].set(title='Selected width across aperture',xlabel='x (µm)',ylabel='y (µm)')
    fig.colorbar(image,ax=axes[1],label='Width (nm)',shrink=.8)
    patches=[]
    for x,y,k,t in zip(xx[mask]*1e6,yy[mask]*1e6,idx,theta):
        if abs(x)>1.8 or abs(y)>1.8:continue
        w,h=rows[k]['width_nm']/1000,rows[k]['length_nm']/1000
        corners=np.array([[-w,-h],[w,-h],[w,h],[-w,h]])/2
        rot=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        patches.append(Polygon(corners@rot.T+[x,y]))
    axes[2].add_collection(PatchCollection(patches,facecolor='#2563eb',edgecolor='none'))
    axes[2].set(xlim=(-2,2),ylim=(-2,2),aspect='equal',title='Actual rectangles: central 4 µm',xlabel='x (µm)',ylabel='y (µm)')
    fig.savefig(OUT/'mapped_layout.png',dpi=160)
    result=dict(pillar_count=int(mask.sum()),pitch_nm=350,height_nm=1000,library=rows,
                rejected_candidates=[dict(width_nm=r['width_nm'],length_nm=r['length_nm'],energy_error=r['energy_error']) for r in allrows if not r['accepted']],
                usage=[dict(width_nm=r['width_nm'],length_nm=r['length_nm'],count=int(n)) for r,n in zip(rows,counts)],
                coverage=[coverage(allrows,t) for t in [.3,.5,.7]],channels=metrics,
                verification='Analytic rotation checked against brute-force search; exact-target identity and FFT Parseval passed.',
                limitations=['Assumed lossless n(SiNx)=2 and n(silica)=1.46.',
                             'Periodic-cell responses; neighbor coupling and rotated-cell scattering not simulated.',
                             'Energy closure is not a finite-duration phase convergence test.',
                             'Single aperture only; CMOS sampling, sensor array and decoder not implemented.'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=['# Simulation-derived dual DH-PSF layout','',
            f"Single radius-40 µm aperture: {mask.sum():,} pillars; pitch 350 nm; height 1000 nm; wavelength 532 nm; focal length 470 µm.",'',
            'The same pillar set implements both circular-polarization targets. Geometry minimizes combined complex-field error; rotation is solved analytically. Cross coefficient is (tx−ty)/2, co coefficient is (tx+ty)/2, referenced to the bare substrate. Geometry-swap degeneracy makes phase coverage modulo 180° sufficient.','',
            '| Channel | RMS phase error | Cross transmission | Energy in fixed ideal main lobes / incident | Lobe spacing |',
            '|---|---:|---:|---:|---:|']
    for m in metrics:
        report.append(f"| {m['channel']} | {m['phase_rms_deg']:.2f}° | {100*m['cross_transmitted_fraction']:.2f}% | {100*m['main_lobe_efficiency_fixed_ideal_regions']:.2f}% | {m['mapped_lobe_separation_um']:.3f} µm |")
    report+=['','Efficiency uses cross-polarization energy inside the ideal mask’s two connected regions above 5% peak, divided by incident aperture power. This fixed reference metric is reported separately from thresholding the mapped PSF itself in results.json. The figure includes co-polarization leakage for an unfiltered detector.','',
             'Response library: FDTDX on CPU; mesh spacings 12.5 nm and 10 nm. A candidate must have |T+R−1| < 0.5% on both principal axes to be included. Simulation durations and any long-run overrides are recorded in results.json. The 110×260 nm circular run changed cross phase by 0.827° between 500 and 1400 fs; one independent circular/linear check at 87.5×262.5 nm differed by 0.315°. These spot checks do not establish convergence of every library entry.','',
             'Verification: '+result['verification'],'','Limitations:']+[f'- {s}' for s in result['limitations']]
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps(dict(pillar_count=result['pillar_count'],channels=metrics,coverage=result['coverage']),indent=2))

if __name__=='__main__':main()
