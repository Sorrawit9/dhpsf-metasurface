"""Extend failed n=2.2 Yee trials using saved complete states; keep source results immutable."""
from pathlib import Path
import json,time,hashlib
import numpy as np
import jax
import jax.numpy as jnp
import psutil
from loguru import logger
from run_unitcell import build
from chunked_unitcell import advance,restore_leaves
from material_index_sweep import replace_pillar_index
from yee_material import staggered_inverse_permittivity
from full_jones_metrics import extract_full,compare_full
B=Path(__file__).parent
SRC=B/'library_n22_yee_fulljones_20261016'
OUT=B/'library_n22_time_extension_20261018'

def write(p,v):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2));q.replace(p)

def main():
    logger.remove();assert len(psutil.Process().cpu_affinity())==8
    gate=json.loads((B/'yee_validation_20261016/PRE_SWEEP_GATE.json').read_text())
    assert gate['ready_for_library_sweep'] and gate['material_layout']=='electric_yee_dual_average_v1'
    entries=json.loads((SRC/'entries_progress.json').read_text())
    cases=[(r['width_nm'],r['length_nm']) for r in entries if not r['accepted_for_trial']]
    assert cases==[(75,250),(100,200),(125,200)],cases
    OUT.mkdir(exist_ok=True)
    digest=hashlib.sha256((SRC/'entries_progress.json').read_bytes()).hexdigest()
    write(OUT/'MANIFEST.json',dict(source=str(SRC),source_entries_sha256=digest,cases_nm=cases,
        n=2.2,grid_nm=12.5,durations_fs=[1600,3200,6400],cpu_ids=psutil.Process().cpu_affinity(),
        method='Restore original 1600fs states with identical 6400fs source configuration; preserve PML and DFT accumulators.',
        criteria=dict(max_power_change=.005,max_phase_change_deg=2,max_axis_energy_error=.005),
        limitations=['Single-grid time extension only; no mesh convergence claim.','Residual field reported separately.','No production library replacement.']))
    refs=[dict(np.load(SRC/f'reference_{p}.npz')) for p in ['x','y']]
    models={}
    for pol in ['x','y']:
        obj,template,cfg,key,epsilon=build(12.5,6400,pol,return_setup=True)
        step=jax.jit(lambda a,s,e,obj=obj,cfg=cfg,key=key:advance(a,s,e,obj,cfg,key))
        models[pol]=(template,cfg,epsilon,step)
    tick=time.perf_counter();results=[]
    for w,l in cases:
        name=f'{w}x{l}';folder=OUT/name;folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():results.append(json.loads((folder/'result.json').read_text()));continue
        for pol in ['x','y']:
            if (folder/f'{pol}_6400.npz').exists():continue
            template,cfg,epsilon,step=models[pol]
            inv=staggered_inverse_permittivity(replace_pillar_index(epsilon('pillar',w,l),2.2))
            arrays=template.aset('inv_permittivities',jnp.asarray(inv)).reset()
            cp=folder/f'checkpoint_{pol}.npz'
            load_cp=cp if cp.exists() else SRC/name/f'checkpoint_{pol}.npz'
            with np.load(load_cp) as saved:
                assert str(saved['case'])==name and str(saved['axis'])==pol
                leaves,tree=jax.tree.flatten(arrays)
                arrays=jax.tree.unflatten(tree,restore_leaves(saved,leaves));start=int(saved['step'])
            assert np.allclose(np.asarray(arrays.inv_permittivities),np.asarray(inv),rtol=0,atol=0)
            for duration in [3200,6400]:
                path=folder/f'{pol}_{duration}.npz'
                if path.exists():continue
                target=round(duration*1e-15/float(cfg.time_step_duration));assert start<=target
                stride=round(200e-15/float(cfg.time_step_duration))
                while start<target:
                    end=min(start+stride,target)
                    _,arrays=step(arrays,jnp.int32(start),jnp.int32(end));jax.block_until_ready(arrays.fields.E);start=end
                    status=dict(case=name,axis=pol,time_fs=start*float(cfg.time_step_duration)*1e15,completed_cases=len(results),total_cases=len(cases),elapsed_s=time.perf_counter()-tick)
                    write(OUT/'STATUS.json',status);print('EXTENSION '+json.dumps(status),flush=True)
                np.savez_compressed(path,**{k:np.asarray(arrays.detector_states[k]['phasor']) for k in ['upstream','transmitted','xz']},tail=float(jnp.max(jnp.abs(arrays.fields.E))))
                leaves,_=jax.tree.flatten(arrays)
                temp=cp.with_name(f'checkpoint_{pol}.tmp.npz')
                np.savez_compressed(temp,case=name,axis=pol,step=start,**{f'a{i}':np.asarray(v) for i,v in enumerate(leaves)})
                temp.replace(cp)
        samples=[]
        for duration in [1600,3200,6400]:
            source=SRC/name if duration==1600 else folder
            runs=[dict(np.load(source/f'{p}_{duration}.npz')) for p in ['x','y']]
            row=extract_full(runs,refs);row.update(duration_fs=duration,tail_x=float(runs[0]['tail']),tail_y=float(runs[1]['tail']))
            samples.append(row);write(folder/f'time{duration}.json',row)
        comparison=compare_full(samples[-2],samples[-1])
        row=dict(width_nm=w,length_nm=l,samples=samples,comparison_3200_6400=comparison,
            accepted_for_trial=bool(comparison['passed'] and not samples[-1]['raw_power_overshoot']),
            legacy_tail_pass=max(samples[-1]['tail_x'],samples[-1]['tail_y'])<.02)
        write(folder/'result.json',row);results.append(row);write(OUT/'results.json',results)
        print('RESULT '+json.dumps({k:v for k,v in row.items() if k!='samples'}),flush=True)
    assert digest==hashlib.sha256((SRC/'entries_progress.json').read_bytes()).hexdigest()
    report=['# n=2.2 time extension','', 'Original library preserved. Only failed trial cases extended.','', '| Shape nm | Converted % at 6400fs | Axis energy error % | Time/energy gates | Trial usable |','|---|---:|---:|---|---|']
    for r in results:
        q=r['samples'][-1];report.append(f"| {r['width_nm']}x{r['length_nm']} | {100*q['cross_power_mean']:.4f} | {100*q['max_axis_energy_error']:.4f} | {r['comparison_3200_6400']['passed']} | {r['accepted_for_trial']} |")
    report+=['','No mesh or experimental validation established by this extension.']
    (OUT/'REPORT.md').write_text('\n'.join(report))
    write(OUT/'STATUS.json',dict(status='COMPLETE_TIME_EXTENSION',completed_cases=len(results),accepted_count=sum(r['accepted_for_trial'] for r in results)))
if __name__=='__main__':main()
