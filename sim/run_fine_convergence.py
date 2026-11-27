"""Adaptive fine-grid test with complete-state checkpoints and matched-time comparisons."""
from pathlib import Path
import json,time
import numpy as np
import jax
import jax.numpy as jnp
import psutil
from loguru import logger
from run_unitcell import build,flux
from material_index_sweep import replace_pillar_index
from chunked_unitcell import advance,restore_leaves

B=Path(__file__).parent;OUT=B/'fine_convergence_20261015';TAG='n2.2_100x225'
DX=6.25
DURATIONS=[400,800,1600,3200,6400]
CRITERIA=dict(temporal_power_max=.005,temporal_phase_max_deg=2.,energy_error_max=.005,
              mesh_power_max=.02,mesh_phase_max_deg=5.,minimum_duration_fs=1600)

def comparison(a,b):
    return dict(max_power_change=max(abs(a[k]-b[k]) for k in ['transmission','cross_power','co_power']),
        phase_change_deg=abs((a['converted_phase_deg']-b['converted_phase_deg']+180)%360-180))

def coarse_path(duration):
    if duration==400:return B/'material_index_20261015/screen400'/(TAG+'.json')
    if duration==800:return B/'material_index_20261015/long800'/(TAG+'.json')
    return B/f'material_time_20261015/time{duration}'/(TAG+'.json')

def main():
    logger.remove();OUT.mkdir(exist_ok=True);assert len(psutil.Process().cpu_affinity())==8
    (OUT/'MANIFEST.json').write_text(json.dumps(dict(criteria=CRITERIA,grid_nm=DX,n=2.2,
        shape_nm=[100,225],wavelength_nm=532,cores=8,milestones_fs=DURATIONS,
        strategy='Continue complete state in 25 fs chunks; stop at >=1.6 ps if two successive milestones pass target-frequency temporal and energy gates.',
        tail_gate='Reported separately; no claim that full residual field has vanished.',
        measured_film_index=False),indent=2))
    reference_path=B/'material_index_20261015/fine400/reference.npz' if DX==6.25 else OUT/'reference.npz'
    if not reference_path.exists():
        solve,eps,_,_=build(DX,80,'circular')
        uniform=tuple(np.asarray(v) for v in solve(eps('homogeneous')))
        bare=tuple(np.asarray(v) for v in solve(eps('bare')))
        incident=flux(uniform[0]);T=flux(bare[1])/incident;R=-flux(bare[0]-uniform[0])/incident
        assert abs(T+R-1)<.001 and abs(T-4*1.46/(1+1.46)**2)<.002
        assert float(uniform[3])<1e-4 and float(bare[3])<1e-4
        np.savez_compressed(reference_path,upstream=uniform[0],bare_e=bare[1][0,0,:2].mean(axis=(1,2,3)),incident_flux=incident,bare_T=T)
        (OUT/'reference_validation.json').write_text(json.dumps(dict(T=T,R=R,energy_balance=T+R,
            homogeneous_tail=float(uniform[3]),bare_tail=float(bare[3])),indent=2))
        print('REFERENCE_PASS '+json.dumps(dict(T=T,R=R,energy_balance=T+R)),flush=True)
        del solve,eps,uniform,bare
    ref=np.load(reference_path)
    objects,arrays,cfg,key,epsilon=build(DX,max(DURATIONS),'circular',return_setup=True)
    arrays=arrays.aset('inv_permittivities',jnp.asarray(replace_pillar_index(epsilon('pillar',100,225),2.2))).reset()
    leaves,structure=jax.tree.flatten(arrays)
    start=0
    if (OUT/'checkpoint.npz').exists():
        with np.load(OUT/'checkpoint.npz') as checkpoint:
            assert int(checkpoint['leaf_count'])==len(leaves)
            restored=restore_leaves(checkpoint,leaves)
            arrays=jax.tree.unflatten(structure,restored);start=int(checkpoint['step'])
        print('RESUMED_STEP '+str(start),flush=True)
    step=jax.jit(lambda a,s,e:advance(a,s,e,objects,cfg,key),donate_argnums=(0,))
    tick=time.perf_counter();rows=[];matched=[];temporal=None
    for duration in DURATIONS:
        target=round(duration*1e-15/float(cfg.time_step_duration))
        rowfile=OUT/f'time{duration}.json'
        if rowfile.exists():row=json.loads(rowfile.read_text())
        else:
            assert start<=target,'Checkpoint has advanced beyond a missing milestone'
            stride=round(25e-15/float(cfg.time_step_duration))
            while start<target:
                end=min(start+stride,target)
                _,arrays=step(arrays,jnp.int32(start),jnp.int32(end))
                jax.block_until_ready(arrays.fields.E);start=end
                progress=dict(total_time_fs=start*float(cfg.time_step_duration)*1e15,
                    target_milestone_fs=duration,elapsed_this_invocation_s=time.perf_counter()-tick)
                (OUT/'STATUS.json').write_text(json.dumps(progress,indent=2))
                print('FINE_PROGRESS '+json.dumps(progress),flush=True)
            up,tr,xz=[np.asarray(arrays.detector_states[k]['phasor']) for k in ['upstream','transmitted','xz']]
            T=flux(tr)/float(ref['incident_flux']);R=-flux(up-ref['upstream'])/float(ref['incident_flux'])
            tx,ty=tr[0,0,:2].mean(axis=(1,2,3))/ref['bare_e']
            c=np.sqrt(float(ref['bare_T']))*(tx-ty)/2;a=np.sqrt(float(ref['bare_T']))*(tx+ty)/2
            scale=np.sqrt(T/(abs(c)**2+abs(a)**2));c*=scale;a*=scale
            row=dict(n=2.2,width_nm=100,length_nm=225,grid_nm=DX,duration_fs=duration,
                transmission=T,reflection=R,energy_balance=T+R,energy_error=abs(T+R-1),
                cross_power=float(abs(c)**2),co_power=float(abs(a)**2),
                converted_phase_deg=float(np.angle(c,deg=True)),retardance_deg=float(np.angle(tx/ty,deg=True)),
                final_max_e=float(jnp.max(jnp.abs(arrays.fields.E))))
            row['raw_power_overshoot']=bool(T>1 or row['cross_power']>1)
            row['legacy_absolute_tail_gate']=row['final_max_e']<.02
            np.savez_compressed(OUT/f'time{duration}.npz',upstream=up,transmitted=tr,xz=xz)
            rowfile.write_text(json.dumps(row,indent=2))
            state_leaves,_=jax.tree.flatten(arrays)
            np.savez_compressed(OUT/'checkpoint.tmp.npz',step=start,leaf_count=len(state_leaves),
                **{f'a{i}':np.asarray(value) for i,value in enumerate(state_leaves)})
            (OUT/'checkpoint.tmp.npz').replace(OUT/'checkpoint.npz')
            print('FINE_MILESTONE '+json.dumps(row),flush=True)
        rows.append(row)
        coarse=json.loads(coarse_path(duration).read_text());mesh=comparison(coarse,row)
        mesh['passed']=mesh['max_power_change']<.02 and mesh['phase_change_deg']<5.
        matched.append(dict(duration_fs=duration,coarse=coarse,fine=row,comparison=mesh))
        if duration==400 and DX==6.25:
            old=json.loads((B/'material_index_20261015/fine400'/(TAG+'.json')).read_text())
            repeat=comparison(old,row)
            assert repeat['max_power_change']<1e-4 and repeat['phase_change_deg']<.01,repeat
            (OUT/'repeat_validation.json').write_text(json.dumps(repeat,indent=2))
        if len(rows)>1:
            temporal=comparison(rows[-2],row)
            temporal['energy_gate']=all(r['energy_error']<.005 for r in rows[-2:])
            temporal['passed']=temporal['max_power_change']<.005 and temporal['phase_change_deg']<2. and temporal['energy_gate']
            if duration>=1600 and temporal['passed']:break
    result=dict(status='COMPLETE',rows=rows,matched=matched,last_temporal=temporal,
        target_frequency_temporal_pass=bool(temporal and temporal['passed']),
        last_matched_mesh_pass=matched[-1]['comparison']['passed'],
        limitations=['Only two meshes; this is a mesh-sensitivity check, not a continuum-limit proof.',
            'Constant lossless n=2.2 is assumed, not measured.',
            'Temporal criteria concern target-frequency observables; residual-field decay remains a separate diagnostic.',
            'Single unit cell, not whole-chip efficiency. No production library or chip changed.'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    for label,key,style in [('12.5 nm','coarse','o-'),(f'{DX:.4g} nm','fine','s--')]:
        times=[p['duration_fs']/1000 for p in matched]
        for ax,metric,mult in zip(axs,['cross_power','converted_phase_deg','energy_balance'],[100,1,100]):
            ax.plot(times,[p[key][metric]*mult for p in matched],style,label=label)
    for ax,title in zip(axs,['Converted incident power (%)','Converted phase (deg)','T + R (%)']):
        ax.set(xlabel='Total simulation time (ps)',ylabel=title);ax.legend();ax.grid(alpha=.2)
    axs[0].axhline(100,color='k',ls=':');axs[2].axhspan(99.5,100.5,color='green',alpha=.1)
    fig.suptitle('Matched-time grid check / n=2.2 / 100 x 225 nm / 532 nm / 8 cores')
    fig.savefig(OUT/'mesh_comparison.png',dpi=160);plt.close(fig)
    lines=['# Matched-time fine-grid check','', '| Total ps | Grid nm | Cross (%) | T+R (%) | Converted phase (deg) |','|---:|---:|---:|---:|---:|']
    for pair in matched:
        for key in ['coarse','fine']:
            r=pair[key];lines.append(f'| {r["duration_fs"]/1000:g} | {r["grid_nm"]:g} | {100*r["cross_power"]:.5f} | {100*r["energy_balance"]:.5f} | {r["converted_phase_deg"]:.5f} |')
    lines+=['',json.dumps(temporal,indent=2),json.dumps(matched[-1]['comparison'],indent=2),'',*result['limitations']]
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print('FINE_COMPLETE '+json.dumps(dict(temporal=temporal,mesh=matched[-1]['comparison'])),flush=True)

if __name__=='__main__':
    import sys
    if '--grid-833' in sys.argv:
        DX=350/42
        OUT=B/'intermediate_833_20261015'
        DURATIONS=[400,800,1600]
    main()
