"""New-library full-chip recovery, detector-noise and angle-error screening."""
from pathlib import Path
import json,time,gc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim_full_chip as chip
from sim_wavefront_recovery import wavefront
from noisy_wavefront_recovery import recover_image

B=Path(__file__).parent;SRC=B/'full_chip_n22_dx125_20261024';OUT=B/'system_validation_n22_20261024'
U=np.array([[1,1],[1j,-1j]])/np.sqrt(2)

def write(name,obj):
    p=OUT/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2),encoding='utf-8');q.replace(p)

def state(stage,**kw):write('STATUS.json',dict(stage=stage,**kw));print(stage,json.dumps(kw),flush=True)

def forward(name,phase,H,C,ids,theta,rotation_error=None):
    dest=OUT/f'camera_{name}.npz'
    if dest.exists():return
    ramp=np.exp(1j*phase).astype(np.complex64);del phase
    t=theta if rotation_error is None else theta+rotation_error
    lp=np.zeros((chip.N,chip.N),np.float32);pure=[np.zeros_like(lp),np.zeros_like(lp)]
    for out in [0,1]:
        fields=[]
        for inp in [0,1]:
            v=C[ids,out,inp].astype(np.complex64)
            if out!=inp:v*=np.exp((2j if out==1 else -2j)*t).astype(np.complex64)
            f=chip.propagate((v*ramp).astype(np.complex64),H)
            pure[inp]+=abs(f)**2;fields.append(f)
        lp+=.5*abs(fields[0]+fields[1])**2
        del fields,f,v;gc.collect()
    images={key:chip.camera_integrate(I) for key,I in [('LCP',pure[0]),('RCP',pure[1]),('LP',lp)]}
    assert all(np.isfinite(v).all() and v.min()>=0 for v in images.values())
    np.savez_compressed(dest,**images,camera_axis_um=(np.arange(chip.CAM_N)-(chip.CAM_N-1)/2)*chip.PIXEL)
    del lp,pure,ramp;gc.collect()

def main():
    OUT.mkdir(exist_ok=True);tick=time.perf_counter()
    with np.load(SRC/'pillar_layout.npz') as g:axis=g['axis_um'];ids=g['library_id'];theta=g['rotation_rad']
    entries=json.loads((SRC/'library.json').read_text())['entries']
    J=np.array([np.array(e['jones_real'])+1j*np.array(e['jones_imag']) for e in entries]);C=U.conj().T@J@U
    H=chip.asm_transfer(chip.N,chip.PITCH*1e-6)
    cases=['flat_control','tilt_xy','defocus','astigmatism','sinusoidal']
    if not (OUT/'camera_flat_control.npz').exists():
        import shutil;shutil.copy2(SRC/'camera_tilt_0.npz',OUT/'camera_flat_control.npz')
    for name in cases[1:]:
        state('FORWARD',case=name)
        forward(name,wavefront(name,axis[None,:],axis[:,None])[0],H,C,ids,theta)
    # Per-post rotation uncertainty only: dimensions and material coefficients stay fixed.
    rng=np.random.default_rng(20261024)
    for deg in [1,2,5]:
        state('ROTATION_TOLERANCE_FORWARD',sigma_deg=deg)
        errors=rng.normal(0,np.deg2rad(deg),theta.shape).astype(np.float32)
        forward(f'rotation_sigma{deg}',np.zeros(theta.shape,np.float32),H,C,ids,theta,errors)
        del errors;gc.collect()
    del H,ids,theta;gc.collect()
    ref=np.load(SRC/'camera_tilt_0.npz');camera_axis=ref['camera_axis_um'];rows=[]
    jobs=[(name,mode,ch,0.,0,'clean') for name in cases for mode in ['LCP','RCP','LP'] for ch in (['LCP','RCP'] if mode=='LP' else [mode])]
    # Photon statistics + independent Gaussian read noise, unquantized photoelectrons.
    jobs += [('defocus',mode,ch,photons,seed,'poisson_read') for photons in [100,1000,10000] for seed in [17,29,43] for mode in ['LCP','RCP','LP'] for ch in (['LCP','RCP'] if mode=='LP' else [mode])]
    jobs += [(f'rotation_sigma{deg}',mode,ch,0.,0,'rotation_tolerance') for deg in [1,2,5] for mode in ['LCP','RCP','LP'] for ch in (['LCP','RCP'] if mode=='LP' else [mode])]
    for i,(name,mode,ch,photons,seed,kind) in enumerate(jobs):
        tag=f'{name}_{mode}_{ch}_{photons:g}_{seed}';ready=OUT/(tag+'.json')
        if ready.exists():rows.append(json.loads(ready.read_text()));continue
        with np.load(OUT/f'camera_{name}.npz') as g:image=g[mode].copy()
        reference=ref[mode]
        if photons:
            scale=photons/float(reference.max());reference=reference*scale
            rr=np.random.default_rng(seed);image=rr.poisson(np.maximum(image*scale,0)).astype(float)+rr.normal(0,3,image.shape)
            # No clipping: background-subtracted read noise may be negative.
        info,arrays,readout=recover_image(reference.copy(),image,camera_axis,ch,'flat_control' if kind=='rotation_tolerance' else name)
        info.update(case=name,input=mode,channel=ch,kind=kind,peak_reference_electrons=photons,read_noise_electrons=3 if photons else 0,seed=seed)
        np.savez_compressed(OUT/(tag+'.npz'),**arrays)
        write(tag+'.json',info);rows.append(info)
        write('partial_results.json',rows);state('DECODING',completed=i+1,total=len(jobs),latest=info)
    groups=[]
    for key in sorted(set((r['kind'],r['case'],r['input'],r['channel'],r['peak_reference_electrons']) for r in rows)):
        selected=[r for r in rows if (r['kind'],r['case'],r['input'],r['channel'],r['peak_reference_electrons'])==key]
        values=[r['opd_rmse_nm'] for r in selected]
        groups.append(dict(kind=key[0],case=key[1],input=key[2],channel=key[3],peak_reference_electrons=key[4],runs=len(values),mean_opd_rmse_nm=float(np.mean(values)),min_opd_rmse_nm=min(values),max_opd_rmse_nm=max(values),failed_fits=sum(r['failed_fits'] for r in selected)))
    limits=['Known layout and channel identity; bounded +/-8 um template shifts, not blind assignment.','Noiseless same-model reference; photon budgets are per-input reference peaks, not equal incident photons.','Poisson shot noise and 3-electron read noise assumed, no measured detector calibration.','Three seeds per photon level; no statistical yield claim.','Rotation errors use one independent random field per level; no dimensional/material/fabrication yield validation.','Normal-incidence library and analytic rotations; neighbor coupling and real oblique response remain separate FDTD tasks.']
    write('results.json',dict(status='COMPLETE',runs=rows,summary=groups,limitations=limits,elapsed_seconds=time.perf_counter()-tick))
    fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,kind in zip(axs,['clean','poisson_read','rotation_tolerance']):
        for mode,ch in [('LCP','LCP'),('RCP','RCP'),('LP','LCP'),('LP','RCP')]:
            g=[r for r in groups if r['kind']==kind and r['input']==mode and r['channel']==ch]
            x=([cases.index(r['case']) for r in g] if kind=='clean' else [r['peak_reference_electrons'] for r in g] if kind=='poisson_read' else [int(r['case'].replace('rotation_sigma','')) for r in g])
            order=np.argsort(x);ax.plot(np.array(x)[order],np.array([r['mean_opd_rmse_nm'] for r in g])[order],'o-',label=f'{mode} / {ch}')
        ax.set(title=kind,ylabel='OPD RMS error (nm)');ax.grid(alpha=.25)
        if kind=='clean':ax.set_xticks(range(5),['flat','tilt','defocus','astig.','sinus.'],rotation=30)
        elif kind=='poisson_read':ax.set_xscale('log');ax.set_xlabel('Reference peak photoelectrons')
        else:ax.set_xlabel('Per-post angle error sigma (deg)')
    axs[0].legend(fontsize=8);fig.suptitle('New n=2.2 chip: calibrated recovery screening / known layout')
    fig.savefig(OUT/'validation_summary.png',dpi=160);plt.close(fig)
    lines=['# New-chip system screening','', '| Kind | Case | Input/readout | Peak electrons | OPD RMS mean (nm) | Failed fits |','|---|---|---|---:|---:|---:|']
    for r in groups:lines.append(f"| {r['kind']} | {r['case']} | {r['input']}/{r['channel']} | {r['peak_reference_electrons']} | {r['mean_opd_rmse_nm']:.4f} | {r['failed_fits']} |")
    lines+=['',*['- '+x for x in limits]];(OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    state('COMPLETE',runs=len(rows),elapsed_seconds=time.perf_counter()-tick)

if __name__=='__main__':main()
