"""Stage 3: tilt and spherical-curvature probes using the local Jones model.

This is a forward-model response test, not a decoder or full-device Maxwell
validation. Circular channels are defined by the target-mask conventions.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.ndimage import label,maximum_filter,gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from map_dual_mask import field_psf,WL,F,DX,N

BASE=Path(__file__).parent
def centers(I,axis):
    # Defocus can connect two lobes above the 5% threshold. Track separated
    # local maxima instead of declaring connected lobes to be a single spot.
    smooth=gaussian_filter(I,1.)
    peakmap=(smooth==maximum_filter(smooth,size=9))&(smooth>.2*smooth.max())
    iy,ix=np.where(peakmap);order=np.argsort(smooth[iy,ix])[::-1]
    selected=[]
    for k in order:
        p=np.array([axis[ix[k]],axis[iy[k]]])
        if all(np.linalg.norm(p-q[0])>3e-6 for q in selected):selected.append((p,float(smooth[iy[k],ix[k]])))
        if len(selected)==3:break
    if len(selected)<2 or selected[1][1]<.2*selected[0][1]:return None
    third_ratio=selected[2][1]/selected[1][1] if len(selected)>2 else 0.
    if third_ratio>.7:return None
    points=[]
    total_energy=0.
    for p,_ in selected[:2]:
        xs=np.flatnonzero(abs(axis-p[0])<2.2e-6);ys=np.flatnonzero(abs(axis-p[1])<2.2e-6)
        gy,gx=np.meshgrid(ys,xs,indexing='ij');inside=(axis[gx]-p[0])**2+(axis[gy]-p[1])**2<(2.2e-6)**2
        iy,ix=gy[inside],gx[inside];w=I[iy,ix];total_energy+=w.sum()
        points.append([np.average(axis[ix],weights=w),np.average(axis[iy],weights=w)])
    points=np.array(points);v=points[1]-points[0]
    return dict(midpoint_um=(points.mean(axis=0)*1e6).tolist(),separation_um=float(np.linalg.norm(v)*1e6),
                angle_deg=float(np.angle(complex(*v),deg=True)%180),two_spot_window_fraction=float(total_energy/I.sum()),third_peak_ratio=third_ratio)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--layout',type=Path,default=BASE/'layout_candidates/original/geometry.npz')
    parser.add_argument('--tag',default='original');args=parser.parse_args()
    g=np.load(args.layout);OUT=BASE/'wavefront_test'/args.tag;OUT.mkdir(exist_ok=True,parents=True)
    x,y=np.meshgrid(g['x_m'],g['y_m']);mask=g['aperture'];c=g['cross_coefficient'];theta=g['rotation_rad']
    quad=np.exp(1j*np.pi*(x*x+y*y)/(WL*F));axis=np.fft.fftshift(np.fft.fftfreq(N,DX))*WL*F
    probes=[dict(name='flat',kind='flat',tilt_x_deg=0.,tilt_y_deg=0.,curvature_inv_mm=0.)]
    for angle in [-1.,-.5,.5,1.]:probes.append(dict(name=f'tilt_x_{angle:g}',kind='tilt',tilt_x_deg=angle,tilt_y_deg=0.,curvature_inv_mm=0.))
    for angle in [-1.,1.]:probes.append(dict(name=f'tilt_y_{angle:g}',kind='tilt',tilt_x_deg=0.,tilt_y_deg=angle,curvature_inv_mm=0.))
    for R in [-32.,-16.,-8.,-4.,4.,8.,16.,32.]:probes.append(dict(name=f'curvature_R_{R:g}mm',kind='curvature',tilt_x_deg=0.,tilt_y_deg=0.,curvature_inv_mm=1/R,radius_mm=R))
    allrows=[];images={};camera_images={};flatstats={};peaks={};camera_rows=[];camera_flat={};camera_peaks={}
    for j,ch in enumerate(['LCP','RCP']):
        pupil=np.zeros(mask.shape,complex);pupil[mask]=c*np.exp((1 if j==0 else -1)*2j*theta)
        leak=np.zeros(mask.shape,complex);leak[mask]=g['co_coefficient']
        for probe in probes:
            phase=2*np.pi/WL*(np.sin(np.deg2rad(probe['tilt_x_deg']))*x+np.sin(np.deg2rad(probe['tilt_y_deg']))*y)
            phase+=np.pi/WL*(x*x+y*y)*probe['curvature_inv_mm']*1000
            I=field_psf(pupil*np.exp(1j*phase),quad)
            camera_I=I+field_psf(leak*np.exp(1j*phase),quad)
            stat=centers(I,axis)
            if probe['kind']=='flat':
                assert stat is not None;flatstats[ch]=stat;peaks[ch]=I.max()
            row=dict(channel=ch,**probe,two_comparable_lobes=stat is not None)
            if stat:
                base=flatstats[ch];shift=np.array(stat['midpoint_um'])-base['midpoint_um']
                expected=F*1e6*np.sin(np.deg2rad([probe['tilt_x_deg'],probe['tilt_y_deg']]))
                angle=(stat['angle_deg']-base['angle_deg']+90)%180-90
                row.update(**stat,shift_um=shift.tolist(),expected_tilt_shift_um=expected.tolist(),
                           tilt_shift_error_um=float(np.linalg.norm(shift-expected)),rotation_from_flat_deg=float(angle))
                if probe['kind']=='tilt':assert row['tilt_shift_error_um']<.7, 'Tilt tracking or Fourier convention needs review.'
            allrows.append(row)
            camera_stat=centers(camera_I,axis)
            if probe['kind']=='flat':
                assert camera_stat is not None;camera_flat[ch]=camera_stat;camera_peaks[ch]=camera_I.max()
            camera_row=dict(channel=ch,**probe,two_comparable_lobes=camera_stat is not None)
            if camera_stat:
                shift=np.array(camera_stat['midpoint_um'])-camera_flat[ch]['midpoint_um']
                expected=F*1e6*np.sin(np.deg2rad([probe['tilt_x_deg'],probe['tilt_y_deg']]))
                rotation=(camera_stat['angle_deg']-camera_flat[ch]['angle_deg']+90)%180-90
                camera_row.update(**camera_stat,shift_um=shift.tolist(),expected_tilt_shift_um=expected.tolist(),
                                  tilt_shift_error_um=float(np.linalg.norm(shift-expected)),rotation_from_flat_deg=float(rotation))
            camera_rows.append(camera_row)
            if probe['name'] in ['flat','tilt_x_-1','tilt_x_1','curvature_R_-8mm','curvature_R_8mm']:
                images[ch,probe['name']]=I;camera_images[ch,probe['name']]=camera_I
    fig,axes=plt.subplots(2,5,figsize=(14,6),layout='constrained')
    display=[('flat','Flat input'),('tilt_x_-1','Tilt x −1°'),('tilt_x_1','Tilt x +1°'),('curvature_R_-8mm','Curvature R=−8 mm'),('curvature_R_8mm','Curvature R=+8 mm')]
    crop=abs(axis)<25e-6;extent=[axis[crop][0]*1e6,axis[crop][-1]*1e6]*2
    for j,ch in enumerate(['LCP','RCP']):
        for k,(name,title) in enumerate(display):
            ax=axes[j,k];ax.imshow((images[ch,name]/peaks[ch])[np.ix_(crop,crop)],origin='lower',extent=extent,cmap='magma',vmin=0,vmax=1)
            ax.set(title=f'{ch}\n{title}',xlabel='x (µm)',ylabel='y (µm)')
    fig.suptitle(f'Cross-polarized wavefront response: {args.tag} / z=470 µm / local Jones + Fresnel model')
    fig.savefig(OUT/'wavefront_psfs.png',dpi=160)
    fig,axes=plt.subplots(2,5,figsize=(14,6),layout='constrained')
    for j,ch in enumerate(['LCP','RCP']):
        for k,(name,title) in enumerate(display):
            ax=axes[j,k];ax.imshow((camera_images[ch,name]/camera_peaks[ch])[np.ix_(crop,crop)],origin='lower',extent=extent,cmap='magma',vmin=0,vmax=1)
            ax.set(title=f'{ch} input\n{title}',xlabel='x (µm)',ylabel='y (µm)')
    fig.suptitle(f'Unfiltered intensity including co-polarization leakage: {args.tag} / continuous detector plane')
    fig.savefig(OUT/'camera_wavefront_psfs.png',dpi=160)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ch,style in [('LCP','o-'),('RCP','s--')]:
        tilt=[r for r in allrows if r['channel']==ch and (r['kind']=='flat' or (r['kind']=='tilt' and r['tilt_y_deg']==0))]
        tilt.sort(key=lambda r:r['tilt_x_deg'])
        axes[0].plot([r['tilt_x_deg'] for r in tilt],[r['shift_um'][0] for r in tilt],style,label=ch)
        curve=[r for r in allrows if r['channel']==ch and r['kind'] in ['flat','curvature'] and r['two_comparable_lobes']]
        curve.sort(key=lambda r:r['curvature_inv_mm'])
        axes[1].plot([r['curvature_inv_mm'] for r in curve],[r['rotation_from_flat_deg'] for r in curve],style,label=ch)
    axes[0].set(title='Tilt translates the two-lobe pattern',xlabel='Equivalent-air x tilt (degrees)',ylabel='Pattern midpoint shift x (µm)')
    axes[1].set(title='Curvature rotates the two-lobe pattern',xlabel='Imposed optical-path curvature (1/mm)',ylabel='Rotation from flat input (degrees)')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.savefig(OUT/'calibration_curves.png',dpi=160)
    result=dict(layout=str(args.layout.resolve()),cases=allrows,camera_cases=camera_rows,
                max_tilt_shift_error_um=max(r['tilt_shift_error_um'] for r in allrows if r['kind']=='tilt' and r['two_comparable_lobes']),
                curvature_cases_with_two_lobes=sum(r['kind']=='curvature' and r['two_comparable_lobes'] for r in allrows),
                unfiltered_curvature_cases_with_two_lobes=sum(r['kind']=='curvature' and r['two_comparable_lobes'] for r in camera_rows),
                unfiltered_max_tilt_shift_error_um=max(r['tilt_shift_error_um'] for r in camera_rows if r['kind']=='tilt' and r['two_comparable_lobes']),
                verification='FFT Parseval per probe; flat two-lobe detection; tilt displacement compared to f*sin(angle).',
                limitations=['Local Jones/Fresnel forward model; includes no neighbor correction or full-lens Maxwell solve.',
                             'Pillar angular response uses local normal-incidence coefficients, not tilted-input unit-cell simulations.',
                             'Tilt is defined by imposed optical-path slope; physical incidence inside silica has a different angle.',
                             'No camera-pixel integration, noise, decoder or wavefront reconstruction is tested.'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['max_tilt_shift_error_um','curvature_cases_with_two_lobes','unfiltered_curvature_cases_with_two_lobes','unfiltered_max_tilt_shift_error_um','verification']},indent=2))

if __name__=='__main__':main()
