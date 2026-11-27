"""Controlled orientation audit using unchanged full-chip v2 effective pupils."""
from pathlib import Path
import gc,json,time
import numpy as np
from scipy.ndimage import maximum_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim_full_chip as chip
from audit_whole_lens_efficiency import asm_transfer

B=Path(__file__).parent;OUT=B/'orientation_audit';OUT.mkdir(exist_ok=True)

def pair(I,x,y,radius=2.7):
    X,Y=np.meshgrid(x,y);W=np.maximum(I-np.percentile(I,20),0)
    dx=float(x[1]-x[0]);size=max(3,int(round(2/dx))|1)
    peaks=np.argwhere((W==maximum_filter(W,size=size))&(W>.2*W.max()))
    peaks=sorted(peaks,key=lambda p:W[tuple(p)],reverse=True)
    chosen=[]
    for j,i in peaks:
        p=np.array([x[i],y[j]])
        if not chosen or np.linalg.norm(p-chosen[0])>=3:chosen.append(p)
        if len(chosen)==2:break
    if len(chosen)<2:raise ValueError('Unresolved pair')
    points=[]
    for p in chosen:
        mass=W*((X-p[0])**2+(Y-p[1])**2<=radius**2)
        points.append(np.array([(mass*X).sum(),(mass*Y).sum()])/mass.sum())
    d=points[1]-points[0]
    return dict(angle_deg=float(np.degrees(np.arctan2(d[1],d[0]))%180),separation_um=float(np.linalg.norm(d)),points_um=[p.tolist() for p in points])

def crop(I,axis,cx,cy):
    sx=abs(axis-cx)<15;sy=abs(axis-cy)<15
    return I[np.ix_(sy,sx)],axis[sx]-cx,axis[sy]-cy

def acquire():
    cache=OUT/'fine_fields.npz'
    if cache.exists():return
    g=np.load(chip.OUT/'effective_chip_pupil.npz');axis=g['axis_um'];c=g['cross_coefficient'];a=g['co_coefficient'];theta=g['rotation_rad']
    H=asm_transfer(chip.N,chip.PITCH*1e-6)
    fineaxis=(np.arange(chip.N)-chip.N/2+.5)*chip.PITCH
    roi=abs(fineaxis)<200;keep={'axis_um':fineaxis[roi]}
    field=chip.propagate(a,H);leak=np.abs(field)**2;del field;gc.collect()
    for ch,hand in [('LCP',1),('RCP',-1)]:
        tick=time.perf_counter()
        pupil=(c*np.exp(hand*2j*theta)).astype(np.complex64)
        field=chip.propagate(pupil,H);I=np.abs(field)**2;del field,pupil;gc.collect()
        keep[ch+'_cross']=I[np.ix_(roi,roi)].copy();I+=leak
        keep[ch+'_total']=I[np.ix_(roi,roi)].copy()
        # Check that reconstruction reproduces the original camera, before interpretation.
        cam=chip.camera_integrate(I);original=np.load(chip.OUT/'camera_tilt_0.npz')[ch]
        assert np.allclose(cam,original,rtol=2e-5,atol=1e-5),np.max(abs(cam-original))
        del I,cam,original;gc.collect()
        pupil=np.empty(c.shape,np.complex64)
        for start in range(0,len(axis),128):
            sl=slice(start,start+128);pupil[sl]=np.exp(1j*chip.channel_phase(axis,ch,sl))
        field=chip.propagate(pupil,H);I=np.abs(field)**2
        keep[ch+'_ideal']=I[np.ix_(roi,roi)].copy()
        del field,I,pupil;gc.collect()
        print(f'ACQUIRED {ch} actual and ideal {time.perf_counter()-tick:.1f}s',flush=True)
    np.savez_compressed(cache,**keep)

def main():
    acquire();f=np.load(OUT/'fine_fields.npz');cam=np.load(chip.OUT/'camera_tilt_0.npz')
    rows=[];allrows=[]
    for ch,cx,cy in [('LCP',40,40),('RCP',80,80)]:
        for label,I,axis in [('camera',cam[ch],cam['camera_axis_um']),('fine_total',f[ch+'_total'],f['axis_um']),('fine_cross',f[ch+'_cross'],f['axis_um']),('fine_ideal',f[ch+'_ideal'],f['axis_um'])]:
            small,x,y=crop(I,axis,cx,cy)
            for radius in [2.,2.7,3.5,4.5]:
                m=pair(small,x,y,radius);m.update(channel=ch,source=label,radius_um=radius,centre_um=[cx,cy],error_deg=float((m['angle_deg']-90+90)%180-90));rows.append(m)
        centres=np.arange(-680,681,80) if ch=='LCP' else np.arange(-640,641,80)
        for iy,cy in enumerate(centres):
            for ix,cx in enumerate(centres):
                if ch=='LCP':tx,ty=ix,iy
                else:tx,ty=int(round(cx/80)),int(round(cy/80))
                target=float(np.rad2deg(chip.PATTERN[ty%2,tx%2]))
                for radius in [2.7,4.5]:
                    small,x,y=crop(cam[ch],cam['camera_axis_um'],cx,cy)
                    try:m=pair(small,x,y,radius)
                    except ValueError:
                        allrows.append(dict(channel=ch,centre_um=[int(cx),int(cy)],radius_um=radius,status='unresolved'));continue
                    m.update(channel=ch,centre_um=[int(cx),int(cy)],radius_um=radius,target_deg=target,error_deg=float((m['angle_deg']-target+90)%180-90),status='resolved');allrows.append(m)
    (OUT/'representative_pairs.json').write_text(json.dumps(rows,indent=2))
    (OUT/'all_apertures.json').write_text(json.dumps(allrows,indent=2))
    summary=[]
    for ch in ['LCP','RCP']:
        for radius in [2.7,4.5]:
            rr=[r for r in allrows if r['channel']==ch and r['radius_um']==radius];ok=[r for r in rr if r['status']=='resolved']
            summary.append(dict(channel=ch,radius_um=radius,count=len(rr),resolved=len(ok),median_abs_angle_error_deg=float(np.median([abs(r['error_deg']) for r in ok])),p95_abs_angle_error_deg=float(np.percentile([abs(r['error_deg']) for r in ok],95)),median_separation_um=float(np.median([r['separation_um'] for r in ok]))))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    fig,axes=plt.subplots(2,4,figsize=(13,7),layout='constrained')
    for j,(ch,cx,cy) in enumerate([('LCP',40,40),('RCP',80,80)]):
        for k,(label,I,axis) in enumerate([('Ideal phase / 0.35 um',f[ch+'_ideal'],f['axis_um']),('Library cross / 0.35 um',f[ch+'_cross'],f['axis_um']),('With leakage / 0.35 um',f[ch+'_total'],f['axis_um']),('Camera / 1.67 um',cam[ch],cam['camera_axis_um'])]):
            small,x,y=crop(I,axis,cx,cy);ax=axes[j,k];ax.imshow(small/small.max(),origin='lower',extent=[x[0],x[-1],y[0],y[-1]],cmap='gray',interpolation='nearest');ax.set(title=f'{ch}: {label}',xlabel='x (um)',ylabel='y (um)')
    fig.suptitle('Unchanged chip: isolate ideal phase, Jones mapping, leakage, camera sampling')
    fig.savefig(OUT/'orientation_controls.png',dpi=150);plt.close(fig)
    (OUT/'cpu_runtime.json').write_text((B/'cpu4_runtime.json').read_text())
    print(json.dumps({'representative_pairs':rows,'whole_array':summary},indent=2))

if __name__=='__main__':main()
