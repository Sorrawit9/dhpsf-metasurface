"""Independent ideal phase-only DH-PSF reference from the paper's vortex model."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent/'ideal_dhpsf'
ROOT.mkdir(exist_ok=True)
N=2048
DX=350e-9
WL=532e-9
FOCUS=470e-6
R=40e-6
xy=(np.arange(N)-N//2)*DX
x,y=np.meshgrid(xy,xy,indexing='xy')
mask=x*x+y*y <= R*R
focal=np.fft.fftshift(np.fft.fftfreq(N,d=DX))*WL*FOCUS
specs=[('LCP target',30e-6,8),('RCP target',15e-6,10)]
results=[]
fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
for row,(name,d,M) in enumerate(specs):
    phase=np.zeros_like(x)
    for j in range(-M,M+1):
        phase += np.arctan2(y,x-j*d)
    pupil=mask*np.exp(1j*phase)
    # At z=f the quadratic focusing phase cancels the Fresnel input quadratic.
    amp=np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil)))
    intensity=np.abs(amp)**2
    regions,count=label(intensity >= .05*intensity.max())
    energy=np.bincount(regions.ravel(),weights=intensity.ravel())
    energy[0]=0
    ids=np.argsort(energy)[-2:]
    centers=[]
    for k in ids:
        iy,ix=np.where(regions==k)
        centers.append([float(focal[ix].mean()),float(focal[iy].mean())])
    separation=float(np.linalg.norm(np.subtract(*centers)))
    efficiency=float(energy[ids].sum()/intensity.sum())
    roi=np.abs(xy)<=R+DX
    target_phase=np.angle(np.exp(1j*(phase-2*np.pi/WL*(x*x+y*y)/(2*FOCUS))))
    np.savez_compressed(ROOT/f'{name.split()[0]}_target_phase.npz',
                        x_m=xy[roi],y_m=xy[roi],aperture=mask[np.ix_(roi,roi)],
                        phase_rad=target_phase[np.ix_(roi,roi)])
    results.append(dict(channel=name,d_um=d*1e6,M=M,vortices=2*M+1,
                        main_lobe_separation_um=separation*1e6,
                        phase_only_energy_fraction=efficiency,
                        threshold_fraction_of_peak=.05,
                        note='Ideal scalar phase-only aperture. Not nanopillar transmission efficiency.'))
    crop=np.abs(focal)<=22e-6
    a=axes[row,0]
    a.imshow((intensity/intensity.max())[np.ix_(crop,crop)],origin='lower',
             extent=(focal[crop][0]*1e6,focal[crop][-1]*1e6,focal[crop][0]*1e6,focal[crop][-1]*1e6),cmap='magma')
    a.set(title=f'{name}: ideal focal-plane PSF',xlabel='x (µm)',ylabel='y (µm)')
    a.text(.02,.98,f'Separation {separation*1e6:.2f} µm\nMain-lobe energy {efficiency*100:.1f}%',
           transform=a.transAxes,va='top',color='white',fontsize=11)
    a=axes[row,1]
    section=intensity[N//2,:]/intensity.max()
    a.plot(focal[crop]*1e6,section[crop],color='#2563eb')
    a.set(title=f'Horizontal profile: d={d*1e6:g} µm, M={M}',xlabel='x (µm)',ylabel='Normalized intensity',ylim=(0,1.1))
    a.grid(alpha=.2)
fig.suptitle('Ideal DH-PSF reference: 532 nm / radius 40 µm / focal length 470 µm',fontsize=14)
fig.savefig(ROOT/'ideal_dhpsf.png',dpi=150)
(ROOT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2))
