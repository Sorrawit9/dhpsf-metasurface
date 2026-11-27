"""Whole-aperture optical-model audit; explicitly not whole-device Maxwell.

Compare scalar Fresnel with angular spectrum, padding and effective-pupil
sampling. Refining the pupil does not resolve physical post geometry.
"""
from pathlib import Path
import json,time,hashlib,gc
import numpy as np
from scipy import fft
from scipy.ndimage import label
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).parent;OUT=BASE/'whole_lens_efficiency';OUT.mkdir(exist_ok=True)
WL=532e-9;FOCUS=470e-6;PITCH=350e-9;RADIUS=40e-6

def two_lobes(I):
    regions,n=label(I>=.05*I.max());energy=np.bincount(regions.ravel(),weights=I.ravel());energy[0]=0
    valid=np.flatnonzero(energy>0);assert len(valid)>=2, 'Two separate main lobes were not resolved.'
    chosen=valid[np.argsort(energy[valid])[-2:]]
    return np.isin(regions,chosen),int(n)

def pupil_refine(pupil,q):return np.repeat(np.repeat(pupil,q,axis=0),q,axis=1)

def asm_transfer(N,dx):
    # Double-precision phase evaluation, single-precision storage/FFT.
    f=2*np.pi*fft.fftfreq(N,dx);k0=2*np.pi/WL
    phase=f[:,None]**2+f[None,:]**2;valid=phase<=k0*k0
    np.subtract(k0*k0,phase,out=phase);np.maximum(phase,0,out=phase);np.sqrt(phase,out=phase)
    phase-=k0;phase*=FOCUS
    H=np.empty((N,N),np.complex64);np.cos(phase,out=H.real);np.sin(phase,out=H.imag);H*=valid
    return H

def propagate(pupil,N,dx,method,H=None):
    canvas=np.zeros((N,N),np.complex64);ny,nx=pupil.shape
    sample=(np.arange(nx)-(nx-1)/2)*dx;xx,yy=np.meshgrid(sample,sample)
    value=pupil
    if method=='fresnel':value=pupil*np.exp(1j*np.pi*(xx*xx+yy*yy)/(WL*FOCUS))
    canvas[N//2-ny//2:N//2-ny//2+ny,N//2-nx//2:N//2-nx//2+nx]=value
    if method=='fresnel':
        field=fft.fftshift(fft.fft2(fft.ifftshift(canvas),workers=4,overwrite_x=True))/N
        axis=fft.fftshift(fft.fftfreq(N,dx))*WL*FOCUS
    else:
        spectrum=fft.fft2(fft.ifftshift(canvas),workers=4,overwrite_x=True);spectrum*=H
        field=fft.fftshift(fft.ifft2(spectrum,workers=4,overwrite_x=True));axis=(np.arange(N)-N//2+(0.5 if nx%2==0 else 0.0))*dx
    I=np.abs(field)**2;total=float(I.sum(dtype=np.float64));input_norm=float(np.sum(abs(pupil)**2))
    assert total<=input_norm*(1+2e-5)+1e-5
    if method=='fresnel':assert np.isclose(total,input_norm,rtol=2e-5)
    crop=abs(axis)<30e-6;small=I[np.ix_(crop,crop)].copy();assert small.max()>=I.max()*(1-1e-5)
    # Check wrap-around/side leakage separately from main-lobe efficiency.
    border_energy=float(I[:16].sum(dtype=np.float64)+I[-16:].sum(dtype=np.float64)+I[16:-16,:16].sum(dtype=np.float64)+I[16:-16,-16:].sum(dtype=np.float64))
    del field,I,canvas
    return small,axis[crop],total,border_energy/max(total,1e-20)

def main():
    g=np.load(BASE/'repaired_layout_2x2_screened/geometry.npz');mask=g['aperture'];theta=g['rotation_rad'];cc=g['cross_coefficient'];aa=g['co_coefficient']
    targets={ch:np.load(BASE/'ideal_dhpsf'/f'{ch}_target_phase.npz')['phase_rad'] for ch in ['LCP','RCP']}
    cpu=json.loads((BASE/'cpu4_runtime.json').read_text());assert cpu['allowed_cpu_ids']==[0,1,2,3]
    (OUT/'cpu_runtime.json').write_text(json.dumps(cpu,indent=2),encoding='utf-8')
    m=psutil.virtual_memory();memory=[]
    for dx in [12.5,25,50]:
        cells=int((80000/dx)**2*(3500/dx));memory.append(dict(grid_nm=dx,cells=cells,minimum_E_H_inverse_eps_GiB=cells*7*4/2**30))
    metadata=dict(ram_total_GiB=m.total/2**30,ram_available_GiB=m.available/2**30,maxwell_memory_lower_bounds=memory,
                  basis='80 x 80 x 3.5 micrometre bounding volume, seven float32 E/H/inverse-epsilon values per cell. PML states, other material arrays, working buffers and margin are omitted.',
                  cell_area_um2=float(mask.sum()*(PITCH*1e6)**2),nominal_circle_area_um2=float(np.pi*(RADIUS*1e6)**2),
                  layout_sha256=hashlib.sha256((BASE/'repaired_layout_2x2_screened/geometry.npz').read_bytes()).hexdigest())
    (OUT/'resource_feasibility.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    settings=[('Fresnel_original','fresnel',2048,1),('ASM_small_box','asm',2048,1),('ASM_large_box','asm',4096,1),('ASM_refined_pupil','asm',8192,2),('ASM_refined_small_box','asm',4096,2),('ASM_finer_pupil','asm',8192,4)]
    results=[];views={};axes_saved={}
    for tag,method,N,q in settings:
        if q>=2:assert psutil.virtual_memory().available>5*2**30, 'Insufficient free RAM for refined optical-model FFT.'
        tick=time.perf_counter();dx=PITCH/q;H=asm_transfer(N,dx) if method=='asm' else None
        fine_mask=pupil_refine(mask,q);ninc=float(fine_mask.sum())
        leak=np.zeros(mask.shape,complex);leak[mask]=aa
        IA,axis,co_total,co_border=propagate(pupil_refine(leak,q),N,dx,method,H)
        for ch,hand in [('LCP',1),('RCP',-1)]:
            pupil=np.zeros(mask.shape,complex);pupil[mask]=cc*np.exp(hand*2j*theta)
            ideal=mask*np.exp(1j*targets[ch])
            II,_,ideal_total,_=propagate(pupil_refine(ideal,q),N,dx,method,H)
            IC,axis,cross_total,cross_border=propagate(pupil_refine(pupil,q),N,dx,method,H)
            ideal_roi,_=two_lobes(II);own_roi,components=two_lobes(IC);unfiltered=IC+IA;camera_roi,camera_components=two_lobes(unfiltered)
            row=dict(setting=tag,method=method,fft_size=N,pupil_refinement=q,effective_dx_nm=dx*1e9,box_width_um=N*dx*1e6,channel=ch,
                     ideal_phase_only_lobe_fraction=float(II[ideal_roi].sum(dtype=np.float64)/ninc),
                     cross_power_scalar_norm_fraction=cross_total/ninc,co_power_scalar_norm_fraction=co_total/ninc,
                     cross_main_lobe_efficiency_fixed_ideal_roi=float(IC[ideal_roi].sum(dtype=np.float64)/ninc),
                     cross_main_lobe_efficiency_own_5pct_roi=float(IC[own_roi].sum(dtype=np.float64)/ninc),
                     unfiltered_main_lobe_efficiency_fixed_ideal_roi=float(unfiltered[ideal_roi].sum(dtype=np.float64)/ninc),
                     unfiltered_main_lobe_efficiency_own_5pct_roi=float(unfiltered[camera_roi].sum(dtype=np.float64)/ninc),
                     cross_components_above_5pct=components,unfiltered_components_above_5pct=camera_components,
                     border_cross_fraction=cross_border,border_co_fraction=co_border,
                     formal_ideal_norm_retained=ideal_total/ninc,
                     limits='Scalar effective-pupil model. Intensities use paraxial plane-power normalization. ASM discards sampled evanescent modes; its retained scalar norm is not an independently computed material transmission.')
            results.append(row);views[tag,ch]=IC/II.max();axes_saved[tag]=axis*1e6
            (OUT/'partial_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print(json.dumps(row),flush=True)
        print(f'FINISHED {tag} {time.perf_counter()-tick:.1f}s',flush=True);del H;gc.collect()
    result=dict(channels=results,normalization='Incident power over the discrete patterned-cell aperture, sum(mask)*pitch^2. Optical-model intensities, not Maxwell flux.',
                limitations=['No full-device Maxwell solve; near-neighbor effects and real material indices remain unvalidated across the aperture.',
                             'Refined pupil holds each isolated-cell coefficient constant within its cell; it does not resolve nanopillars.',
                             'Periodic FFT box and scalar propagation; box-size convergence is tested for the focal-region observable.',
                             'No noise or detector pixel integration; unfiltered intensity includes orthogonal polarization leakage.'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(2,3,figsize=(11,7),layout='constrained')
    for j,ch in enumerate(['LCP','RCP']):
        for k,tag in enumerate(['Fresnel_original','ASM_large_box','ASM_finer_pupil']):
            axis=axes_saved[tag];I=views[tag,ch];axs[j,k].imshow(I,origin='lower',extent=[axis[0],axis[-1]]*2,cmap='magma',vmin=0,vmax=1)
            axs[j,k].set(title=f'{ch}: {tag}',xlabel='x (um)',ylabel='y (um)')
    fig.suptitle('Whole-aperture focal prediction / isolated-cell Jones effective pupil\nPropagation-method audit; whole-lens Maxwell efficiency remains unvalidated')
    fig.savefig(OUT/'whole_lens_psfs.png',dpi=160);plt.close(fig)
    print('WHOLE_APERTURE_MODEL_AUDIT_FINISHED',flush=True)
if __name__=='__main__':main()

