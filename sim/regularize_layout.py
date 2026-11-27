"""Candidate layouts trading Jones target error against abrupt geometry changes.

These are hypotheses to test with Maxwell patches, not validated corrections.
"""
from pathlib import Path
import json,csv
import numpy as np
from map_dual_mask import field_psf,lobes,WL,F,DX,N

BASE=Path(__file__).parent;OUT=BASE/'layout_candidates';OUT.mkdir(exist_ok=True)

def physical_features(idx,features,mask):
    values=features[:,idx,np.arange(mask.size).reshape(mask.shape)]
    return values*mask[None]

def main():
    library=json.loads((BASE/'mapped_dhpsf/results.json').read_text())['library']
    original=np.load(BASE/'mapped_dhpsf/mapped_geometry.npz')
    ts=[np.load(BASE/'ideal_dhpsf'/f'{s}_target_phase.npz') for s in ['LCP','RCP']]
    mask=ts[0]['aperture'];shape=mask.shape
    c=np.array([complex(r['c_real'],r['c_imag']) for r in library]);a=np.array([complex(r['a_real'],r['a_imag']) for r in library])
    pl,pr=[t['phase_rad'].ravel() for t in ts]
    b=c[:,None]*np.exp(-1j*pl)[None]+c.conj()[:,None]*np.exp(1j*pr)[None]
    cost=(2+2*abs(c[:,None])**2-2*abs(b)).reshape((len(c),*shape))
    theta=(-np.angle(b)/2).reshape(cost.shape)
    w=np.array([r['width_nm']/100 for r in library])[:,None,None]
    h=np.array([r['length_nm']/100 for r in library])[:,None,None]
    anisot=h-w
    features=np.stack([np.broadcast_to(w,theta.shape),np.broadcast_to(h,theta.shape),anisot*np.cos(2*theta),anisot*np.sin(2*theta)])
    original_ids=np.full(shape,0,dtype=int);original_ids[mask]=original['library_id']
    yy,xx=np.indices(shape);parity=(xx+yy)%2
    flat=np.arange(mask.size).reshape(shape)
    minimum=cost.min(axis=0)
    def get_features(ids):return features.reshape((4,len(c),-1))[:,ids,flat]*mask[None]
    def objective(ids,lam):
        selected=get_features(ids)
        data=float(cost[ids,yy,xx][mask].sum());edge=0.
        for axis in [0,1]:
            valid=mask & np.roll(mask,-1,axis=axis)
            valid[-1,:]=False if axis==0 else valid[-1,:]
            if axis==1:valid[:,-1]=False
            edge+=float(((selected-np.roll(selected,-1,axis=axis+1))**2).sum(axis=0)[valid].sum())
        return data+lam*edge/4,edge
    quad=np.exp(1j*np.pi*(ts[0]['x_m'][None,:]**2+ts[0]['y_m'][:,None]**2)/(WL*F))
    focal=np.fft.fftshift(np.fft.fftfreq(N,DX))*WL*F
    regions=[lobes(field_psf(mask*np.exp(1j*t['phase_rad']),quad),focal)[0] for t in ts]
    summaries=[]
    for name,lam in [('original',0.),('smooth_003',.003),('smooth_010',.010),('smooth_030',.030)]:
        ids=original_ids.copy();objective_history=[objective(ids,lam)[0]]
        if lam:
            for iteration in range(12):
                changed=0
                for side in [0,1]:
                    current=get_features(ids);neighbor_sum=np.zeros_like(current);count=np.zeros(shape)
                    for axis in [0,1]:
                        for shift in [-1,1]:
                            valid=np.roll(mask,shift,axis=axis)
                            if axis==0:valid[0 if shift==1 else -1,:]=False
                            else:valid[:,0 if shift==1 else -1]=False
                            neighbor_sum+=np.roll(current,shift,axis=axis+1)*valid[None]
                            count+=valid
                    penalty=count[None]*(features**2).sum(axis=0)-2*(features*neighbor_sum[:,None]).sum(axis=0)
                    scores=cost+lam*penalty/4
                    scores=np.where(cost<=minimum[None]+.04,scores,np.inf)
                    choices=np.argmin(scores,axis=0)
                    active=mask&(parity==side);changed+=int(np.sum(ids[active]!=choices[active]));ids[active]=choices[active]
                value,_=objective(ids,lam);assert value<=objective_history[-1]+1e-7
                objective_history.append(value)
                if not changed:break
        rotation=theta[ids,yy,xx][mask];selected=ids[mask]
        metrics=[]
        for j,ch in enumerate(['LCP','RCP']):
            coeff=c[selected]*np.exp((1 if j==0 else -1)*2j*rotation)
            pupil=np.zeros(shape,complex);pupil[mask]=coeff
            I=field_psf(pupil,quad)
            metrics.append(dict(channel=ch,phase_rms_deg=float(np.rad2deg(np.sqrt(np.mean(np.angle(coeff*np.exp(-1j*ts[j]['phase_rad'][mask]))**2)))),
                                main_lobe_efficiency_fixed_regions=float(I[regions[j]].sum()/mask.sum()),cross_transmission=float(np.mean(abs(coeff)**2))))
        folder=OUT/name;folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/'geometry.npz',x_m=ts[0]['x_m'],y_m=ts[0]['y_m'],aperture=mask,library_id=selected,
                            rotation_rad=rotation,cross_coefficient=c[selected],co_coefficient=a[selected])
        X,Y=np.meshgrid(ts[0]['x_m'],ts[0]['y_m']);rot=np.remainder(np.rad2deg(rotation),180.);rot[rot>=180]=0
        with (folder/'pillar_layout.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f);writer.writerow(['x_um','y_um','width_nm','length_nm','rotation_deg','library_id'])
            for x,y,k,t in zip(X[mask]*1e6,Y[mask]*1e6,selected,rot):writer.writerow([x,y,library[k]['width_nm'],library[k]['length_nm'],t,k])
        _,edge=objective(ids,lam)
        summary=dict(name=name,lambda_geometry=lam,changed_pillars=int(np.sum(selected!=original['library_id'])),geometry_edge_score=edge,
                     objective_history=objective_history,channels=metrics,library=library,
                     status='Candidate only: requires Maxwell-patch comparison before selection.')
        (folder/'results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');summaries.append(summary)
    (OUT/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    print(json.dumps([{k:s[k] for k in ['name','changed_pillars','geometry_edge_score','channels']} for s in summaries],indent=2))

if __name__=='__main__':main()
