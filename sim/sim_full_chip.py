"""Paper-scale reconstructed chip, local Jones + coherent angular spectrum.

Not a Maxwell solve of all nanopillars or an exact reproduction of source GDS.
"""
from pathlib import Path
import json,time,gc
import numpy as np
from scipy import fft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from map_dual_mask import choose,verify_mapping
from audit_whole_lens_efficiency import asm_transfer
BASE=Path(__file__).parent;OUT=BASE/'full_chip_sim_v2';OUT.mkdir(exist_ok=True)
PITCH=.35;SIZE=1440.;CELL=80.;F=470.;WL=.532;N=8192;PIXEL=1.67;CAM_N=1024
PATTERN=np.deg2rad(np.array([[45.,135.],[0.,90.]]))

def channel_phase(axis,ch,yslice):
    # Micrometres. Nearest square phase windows; R has half-shifted centres
    # and partial windows at the chip boundary, inferred from periodic Fig.1e.
    x=axis[None,:];y=axis[yslice,None]
    if ch=='LCP':
        ix=np.floor((x+SIZE/2)/CELL).astype(int);iy=np.floor((y+SIZE/2)/CELL).astype(int)
        cx=-680.+CELL*ix;cy=-680.+CELL*iy;d,M=30.,8
    else:
        ix=np.floor((x+CELL/2)/CELL).astype(int);iy=np.floor((y+CELL/2)/CELL).astype(int)
        cx=CELL*ix;cy=CELL*iy;d,M=15.,10
    angle=PATTERN[np.remainder(iy,2),np.remainder(ix,2)]
    u=(x-cx)*np.cos(angle)+(y-cy)*np.sin(angle);v=-(x-cx)*np.sin(angle)+(y-cy)*np.cos(angle)
    # arg(exp(i*angle)*(u+i*v-j*d)) contributes angle for EACH vortex.
    # Retain this per-aperture phase to match the published global formula.
    phase=(2*M+1)*angle+np.zeros_like(u)
    for j in range(-M,M+1):phase+=np.arctan2(v,u-j*d)
    phase-=np.pi*((x-cx)**2+(y-cy)**2)/(WL*F)
    return np.angle(np.exp(1j*phase)).astype(np.float32)

def construct():
    lib=json.loads((BASE/'mapped_dhpsf/results.json').read_text())['library'];cc=np.array([complex(r['c_real'],r['c_imag']) for r in lib]);aa=np.array([complex(r['a_real'],r['a_imag']) for r in lib])
    n=int(np.floor(SIZE/PITCH));axis=(np.arange(n)-(n-1)/2)*PITCH
    ids=np.empty((n,n),np.uint8);theta=np.empty((n,n),np.float32)
    verify_mapping()
    for start in range(0,n,128):
        stop=min(n,start+128);sl=slice(start,stop)
        pl=channel_phase(axis,'LCP',sl);pr=channel_phase(axis,'RCP',sl)
        idx,t=choose(pl.ravel(),pr.ravel(),cc);ids[sl]=idx.reshape(pl.shape);theta[sl]=t.reshape(pl.shape)
        if start%512==0:print(f'CHIP_MAPPING rows {stop}/{n}',flush=True)
    c=cc[ids].astype(np.complex64);a=aa[ids].astype(np.complex64)
    np.savez_compressed(OUT/'effective_chip_pupil.npz',axis_um=axis,library_id=ids,rotation_rad=theta,cross_coefficient=c,co_coefficient=a)
    meta=dict(nanopillar_sites=n*n,actual_model_width_um=n*PITCH,nominal_chip_width_um=SIZE,LCP_complete_subapertures=324,RCP_complete_subapertures=289,RCP_partial_boundary_windows=72,
              orientation_pattern_degrees=PATTERN.tolist(),note='Pattern stored in radians in orientation_pattern_degrees field is corrected by exporter.',
              assumptions=['Reconstructed square phase windows on an 80 um lattice; not repeated isolated circular lens masks.',
                           'RCP centres are displaced by 40 um in each direction relative to LCP; boundary partial R windows included by periodic extrapolation.',
                           'Four orientations in a chosen global coordinate convention. Exact original array phase/GDS is unavailable.',
                           'One common physical Jones map is selected for BOTH targets at every site. No independent physical chips are overlaid.',
                           'Uses existing isolated-cell library, assumed lossless indices; sparse six local repairs are not tiled or generalized.',
                           'The pitch-cell field is homogenized; individual post geometry and all-chip coupling are not solved.'])
    meta['orientation_pattern_degrees']=np.rad2deg(PATTERN).tolist();meta.pop('note')
    (OUT/'layout_manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return axis,ids,theta,c,a

def camera_integrate(I):
    # Exact area sums for a piecewise-constant sampled intensity, including
    # fractional fine-cell overlaps at the camera pixel boundaries.
    ny,nx=I.shape;assert nx==ny==N
    S=np.zeros((N+1,N+1),np.float64)
    np.cumsum(I,axis=0,dtype=np.float64,out=S[1:,1:]);np.cumsum(S[1:,1:],axis=1,out=S[1:,1:])
    edge=(np.arange(CAM_N+1)-CAM_N/2)*PIXEL;f=edge/PITCH+N/2
    idx=np.floor(f).astype(int);w=f-idx;assert idx.min()>=0 and idx.max()<N
    v=((1-w)[:,None]*(1-w)[None,:]*S[idx[:,None],idx[None,:]]+
       w[:,None]*(1-w)[None,:]*S[(idx+1)[:,None],idx[None,:]]+
       (1-w)[:,None]*w[None,:]*S[idx[:,None],(idx+1)[None,:]]+
       w[:,None]*w[None,:]*S[(idx+1)[:,None],(idx+1)[None,:]])
    cam=(v[1:,1:]-v[:-1,1:]-v[1:,:-1]+v[:-1,:-1])*PITCH**2
    assert cam.min()>-1e-7
    return np.maximum(cam,0).astype(np.float32)

def propagate(pupil,H):
    canvas=np.zeros((N,N),np.complex64);n=pupil.shape[0];assert n%2==0
    canvas[N//2-n//2:N//2+n//2,N//2-n//2:N//2+n//2]=pupil
    spectrum=fft.fft2(fft.ifftshift(canvas),workers=4,overwrite_x=True);spectrum*=H
    field=fft.fftshift(fft.ifft2(spectrum,workers=4,overwrite_x=True))
    return field

def main():
    tick=time.perf_counter();cpu=json.loads((BASE/'cpu4_runtime.json').read_text());assert cpu['allowed_cpu_ids']==[0,1,2,3]
    (OUT/'cpu_runtime.json').write_text(json.dumps(cpu,indent=2),encoding='utf-8')
    saved=OUT/'effective_chip_pupil.npz'
    if saved.exists():
        g=np.load(saved);axis=g['axis_um'];ids=g['library_id'];theta=g['rotation_rad'];c=g['cross_coefficient'];a=g['co_coefficient']
    else:axis,ids,theta,c,a=construct()
    H=asm_transfer(N,PITCH*1e-6);n=axis.size;incident_area=n*n*PITCH**2;results=[];images={}
    for angle in [0.,1.,9.4]:
        ramp=np.exp(2j*np.pi/WL*np.sin(np.deg2rad(angle))*axis).astype(np.complex64)[None,:]
        co=propagate(a*ramp,H);lp=np.zeros((N,N),np.float32);probe={}
        for ch,hand in [('LCP',1),('RCP',-1)]:
            pupil=(c*np.exp(hand*2j*theta)*ramp).astype(np.complex64)
            cross=propagate(pupil,H);pure_I=np.abs(cross)**2+np.abs(co)**2
            fullnorm=float(pure_I.sum(dtype=np.float64)/n**2);cam=camera_integrate(pure_I)
            assert cam.sum(dtype=np.float64)<=pure_I.sum(dtype=np.float64)*PITCH**2*(1+1e-6)
            probe[ch]=cam
            # Coherent LP input: co and cross components interfere within each
            # output spin; orthogonal output spins add in intensity.
            lp+=.5*np.abs(co+cross)**2
            results.append(dict(tilt_x_deg=angle,input=ch,scalar_output_norm_fraction=fullnorm,camera_window_fraction_of_incident=float(cam.sum(dtype=np.float64)/incident_area),camera_window_retention=float(cam.sum(dtype=np.float64)/(pure_I.sum(dtype=np.float64)*PITCH**2)),
                                imposed_phase_fresnel_shift_um=float(F*np.sin(np.deg2rad(angle))),limits='Synthetic optical-path tilt; post Jones responses remain normal-incidence values. Not angular-response or dynamic-range validation.'))
            del cross,pure_I,pupil;gc.collect()
        camlp=camera_integrate(lp);probe['LP']=camlp
        localLP=.5*(np.abs(a+c*np.exp(2j*theta))**2+np.abs(a+c*np.exp(-2j*theta))**2)
        lp_norm=float(lp.sum(dtype=np.float64)/n**2);input_lp_norm=float(localLP.sum(dtype=np.float64)/n**2)
        assert lp_norm<=input_lp_norm*(1+2e-5)
        results.append(dict(tilt_x_deg=angle,input='LP',scalar_output_norm_fraction=lp_norm,camera_window_fraction_of_incident=float(camlp.sum(dtype=np.float64)/incident_area),camera_window_retention=float(camlp.sum(dtype=np.float64)/(lp.sum(dtype=np.float64)*PITCH**2)),
                            coherent_input=True,limits='Orthogonal spin outputs combined coherently within each spin; no photon/read noise or CMOS spectral response.'))
        np.savez_compressed(OUT/f'camera_tilt_{angle:g}.npz',**probe,pixel_pitch_um=PIXEL,camera_axis_um=(np.arange(CAM_N)-(CAM_N-1)/2)*PIXEL)
        images[angle]=probe['LP'];(OUT/'partial_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print(f'CHIP_PROBE_FINISHED tilt={angle} '+json.dumps(results[-3:]),flush=True)
        del co,lp,localLP;gc.collect()
    fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained');camaxis=(np.arange(CAM_N)-(CAM_N-1)/2)*PIXEL
    for col,angle in enumerate([0.,1.,9.4]):
        I=images[angle];axes[0,col].imshow(I/I.max(),origin='lower',extent=[camaxis[0],camaxis[-1]]*2,cmap='magma',vmin=0,vmax=1)
        axes[0,col].set(title=f'Whole chip: LP / tilt {angle:g} deg',xlabel='x (um)',ylabel='y (um)')
        selected=abs(camaxis)<180;small=I[np.ix_(selected,selected)];v=camaxis[selected]
        axes[1,col].imshow(small/I.max(),origin='lower',extent=[v[0],v[-1]]*2,cmap='magma',vmin=0,vmax=1)
        axes[1,col].set(title='Central window',xlabel='x (um)',ylabel='y (um)')
    fig.suptitle('Reconstructed 1.44 mm metasurface chip / coherent Jones + ASM\nCamera integration: 1.67 um pixels; not an all-post Maxwell simulation')
    fig.savefig(OUT/'whole_chip_camera.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for k,ch in enumerate(['LCP','RCP']):
        p=channel_phase(axis,ch,slice(None,None,8));p=p[:,::8]
        axes[k].imshow(p,origin='lower',extent=[axis[0],axis[-1]]*2,cmap='twilight',vmin=-np.pi,vmax=np.pi);axes[k].set(title=f'Reconstructed {ch} target',xlabel='x (um)',ylabel='y (um)')
    fig.savefig(OUT/'whole_chip_phase.png',dpi=160);plt.close(fig)
    result=dict(probes=results,metasurface_scope='Entire reconstructed 1.44 mm chip; common Jones map at every pitch cell.',camera=dict(pixels=[CAM_N,CAM_N],pixel_pitch_um=PIXEL,window_width_um=CAM_N*PIXEL,description='Central sensor window covering the chip and displaced spots; not an electronic CMOS-device simulation.'),
                elapsed_seconds=time.perf_counter()-tick,full_chip_Maxwell_simulated=False,
                limitations=['Layout reconstructed from the publication, not original GDS; exact border and orientation conventions are assumptions.',
                             'Normal-incidence isolated-cell coefficients, scalar free-space propagation and pitch-cell effective fields.',
                             'No all-chip electromagnetic neighbor coupling, cover-glass/adhesive optical stack, detector noise, decoder or dynamic-range validation.',
                             'Camera-window collected fraction is not main-lobe focusing efficiency.'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('FULL_CHIP_OPTICAL_MODEL_FINISHED '+json.dumps({'elapsed_seconds':result['elapsed_seconds'],'mapped_sites':n*n}),flush=True)
if __name__=='__main__':main()

