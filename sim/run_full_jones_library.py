"""Nine trial geometries measured with separate x and y sources, eight cores."""
from pathlib import Path
import json,time,shutil
import numpy as np
import jax
import jax.numpy as jnp
import psutil
from loguru import logger
from run_unitcell import build
from chunked_unitcell import advance,restore_leaves
from material_index_sweep import replace_pillar_index
from full_jones_metrics import flux,extract_full,compare_full

B=Path(__file__).parent;OUT=B/'library_n22_fulljones_20261016'
YEE=False
CASES=[(100,225)]+[(w,l) for w in [75,100,125] for l in [200,225,250] if (w,l)!=(100,225)]

def make_step(obj,cfg,key):
    return jax.jit(lambda a,s,e:advance(a,s,e,obj,cfg,key))

def validate_superposition(folder,refs):
    circular=np.load(B/'yee_validation_20261016/dx125/100x225/circular_800.npz' if YEE else B/'material_index_20261015/long800/n2.2_100x225.npz')
    reference=np.load(B/'material_index_20261015/long800/reference.npz')
    uc=reference['upstream'][0,0,:2].mean(axis=(1,2,3))
    predicted=np.zeros(2,complex)
    for k,pol in enumerate(['x','y']):
        lin=np.load(folder/f'{pol}_800.npz')
        inc=refs[k]['upstream'][0,0,k].mean()
        predicted+=lin['transmitted'][0,0,:2].mean(axis=(1,2,3))*(uc[k]/inc)
    actual=circular['transmitted'][0,0,:2].mean(axis=(1,2,3))
    error=float(np.linalg.norm(predicted-actual)/np.linalg.norm(actual))
    result=dict(passed=error<.001,relative_mean_output_vector_error=error,
        method='Two true linear sources predict independently recorded circular-input transmitted mean field at same 800 fs.')
    (OUT/'superposition_validation.json').write_text(json.dumps(result,indent=2))
    print('FULL_JONES_SUPERPOSITION '+json.dumps(result),flush=True)
    assert result['passed'],result

def main():
    logger.remove();OUT.mkdir(exist_ok=True);assert len(psutil.Process().cpu_affinity())==8
    gate=B/'yee_validation_20261016/PRE_SWEEP_GATE.json' if YEE else OUT/'PRE_SWEEP_GATE.json'
    if not gate.exists() or not json.loads(gate.read_text()).get('ready_for_library_sweep',False):
        raise RuntimeError('Library sweep held: pre-sweep physics validation has not passed. Run diagnostics and resolve the recorded failures first.')
    if YEE:
        assert json.loads(gate.read_text())['material_layout']=='electric_yee_dual_average_v1'
        pilot=B/'yee_validation_20261016/dx125'
        for pol in ['x','y']:
            if not (OUT/f'reference_{pol}.npz').exists():shutil.copy2(pilot/f'reference_{pol}.npz',OUT/f'reference_{pol}.npz')
        cell=OUT/'100x225';cell.mkdir(exist_ok=True)
        for pol in ['x','y']:
            for duration in [400,800,1600]:
                if not (cell/f'{pol}_{duration}.npz').exists():shutil.copy2(pilot/f'100x225/{pol}_{duration}.npz',cell/f'{pol}_{duration}.npz')
            if not (cell/f'checkpoint_{pol}.npz').exists():shutil.copy2(pilot/f'100x225/checkpoint_{pol}.npz',cell/f'checkpoint_{pol}.npz')
        check=json.loads((pilot/'superposition_validation.json').read_text())
        (OUT/'superposition_validation.json').write_text(json.dumps(dict(passed=check['passed'],
            relative_mean_output_vector_error=check['relative_mean_field_error'],source=str(pilot/'superposition_validation.json')),indent=2))
    manifest=dict(n=2.2,n_is_assumed=True,grid_nm=12.5,height_nm=1000,pitch_nm=350,wavelength_nm=532,silica_n=1.46,
        cpu_ids=psutil.Process().cpu_affinity(),cases_nm=CASES,durations_fs=[400,800,1600],
        method='Two independent true x/y source runs at identical geometry; full 2x2 complex Jones matrix.',
        phase_reference='Bare silica/air interface per input axis; amplitudes normalized to incident power.',
        criteria=dict(max_axis_energy_error=.005,max_temporal_power_change=.005,max_diagonal_phase_change_deg=2),
        acceptance='Trial use requires time/axis-energy gates and no final raw power overshoot.',
        original_n2_library_preserved=True,
        material_layout='electric_yee_dual_average_v1' if YEE else 'shared_cell_map',
        reason='Component-aligned material maps passed representative symmetry, temporal, mesh and source tests.' if YEE else 'Circular-only diagonal recovery failed independent linear-input check; off-diagonal response retained.')
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    refs=[];models={}
    for k,pol in enumerate(['x','y']):
        path=OUT/f'reference_{pol}.npz'
        if not path.exists():
            solve,eps,_,_=build(12.5,80,pol)
            u=tuple(np.asarray(v) for v in solve(eps('homogeneous')))
            bare=tuple(np.asarray(v) for v in solve(eps('bare')))
            sinc=flux(u[0]);T=flux(bare[1])/sinc;R=-flux(bare[0]-u[0])/sinc
            assert abs(T+R-1)<.001 and abs(T-4*1.46/(1+1.46)**2)<.002
            assert float(u[3])<1e-4 and float(bare[3])<1e-4
            assert abs(u[0][0,0,1-k].mean())<1e-5*abs(u[0][0,0,k].mean())
            np.savez_compressed(path,upstream=u[0],bare_e=bare[1][0,0,k].mean(),bare_T=T,incident_flux=sinc,
                bare_transmitted=bare[1],bare_R=R)
            print('LINEAR_REFERENCE '+pol+' '+json.dumps(dict(T=T,R=R)),flush=True)
            del solve,eps,u,bare
        refs.append(dict(np.load(path)))
        obj,template,cfg,key,epsilon=build(12.5,6400 if YEE else 1600,pol,return_setup=True)
        models[pol]=(template,cfg,epsilon,make_step(obj,cfg,key))
    tick=time.perf_counter();entries=[]
    for w,l in CASES:
        name=f'{w}x{l}';folder=OUT/name;folder.mkdir(exist_ok=True)
        if (folder/'entry.json').exists():entries.append(json.loads((folder/'entry.json').read_text()));continue
        for pol in ['x','y']:
            template,cfg,epsilon,step=models[pol]
            inv=replace_pillar_index(epsilon('pillar',w,l),2.2)
            assert np.isclose(inv,1/2.2**2,atol=1e-7,rtol=0).sum()==round(w/12.5)*round(l/12.5)*80
            if YEE:
                from yee_material import staggered_inverse_permittivity
                inv=staggered_inverse_permittivity(inv)
                np.savez_compressed(folder/'material.npz',yee_inverse=inv)
            arrays=template.aset('inv_permittivities',jnp.asarray(inv)).reset();start=0
            checkpoint=OUT/'checkpoint.npz'
            if checkpoint.exists():
                with np.load(checkpoint) as saved:
                    if str(saved['case'])==name and str(saved['axis'])==pol:
                        leaves,structure=jax.tree.flatten(arrays)
                        arrays=jax.tree.unflatten(structure,restore_leaves(saved,leaves))
                        start=int(saved['step'])
            for duration in [400,800,1600]:
                if (folder/f'{pol}_{duration}.npz').exists():continue
                target=round(duration*1e-15/float(cfg.time_step_duration));assert start<=target
                stride=round(100e-15/float(cfg.time_step_duration))
                while start<target:
                    end=min(start+stride,target)
                    _,arrays=step(arrays,jnp.int32(start),jnp.int32(end));jax.block_until_ready(arrays.fields.E);start=end
                    progress=dict(case=name,axis=pol,completed_cases=len(entries),total_cases=9,
                        time_fs=start*float(cfg.time_step_duration)*1e15,elapsed_s=time.perf_counter()-tick)
                    (OUT/'STATUS.json').write_text(json.dumps(progress,indent=2))
                    print('FULL_LIBRARY_PROGRESS '+json.dumps(progress),flush=True)
                np.savez_compressed(folder/f'{pol}_{duration}.npz',
                    **{k:np.asarray(arrays.detector_states[k]['phasor']) for k in ['upstream','transmitted','xz']},
                    tail=float(jnp.max(jnp.abs(arrays.fields.E))))
                leaves,_=jax.tree.flatten(arrays)
                np.savez_compressed(OUT/'checkpoint.tmp.npz',case=name,axis=pol,step=start,
                    **{f'a{i}':np.asarray(value) for i,value in enumerate(leaves)})
                (OUT/'checkpoint.tmp.npz').replace(checkpoint)
                if YEE and duration==1600:shutil.copy2(checkpoint,folder/f'checkpoint_{pol}.npz')
                if (w,l)==(100,225) and pol=='y' and duration==800:validate_superposition(folder,refs)
        samples=[]
        for duration in [400,800,1600]:
            runs=[dict(np.load(folder/f'{pol}_{duration}.npz')) for pol in ['x','y']]
            row=extract_full(runs,refs);row.update(duration_fs=duration,final_max_e_x=float(runs[0]['tail']),final_max_e_y=float(runs[1]['tail']))
            (folder/f'time{duration}.json').write_text(json.dumps(row,indent=2));samples.append(row)
        temporal=compare_full(samples[-2],samples[-1]);entry=dict(samples[-1])
        entry.update(width_nm=w,length_nm=l,n=2.2,grid_nm=12.5,height_nm=1000,pitch_nm=350,
            temporal_check=temporal,accepted_for_trial=bool(temporal['passed'] and not entry['raw_power_overshoot']),
            mesh_verified_full_jones=bool(YEE and (w,l)==(100,225)),legacy_absolute_tail_gate=max(entry['final_max_e_x'],entry['final_max_e_y'])<.02)
        entry['status']='USABLE_TRIAL' if entry['accepted_for_trial'] else 'NEEDS_MORE_VALIDATION'
        (folder/'entry.json').write_text(json.dumps(entry,indent=2));entries.append(entry)
        (OUT/'entries_progress.json').write_text(json.dumps(entries,indent=2))
        print('FULL_LIBRARY_ENTRY '+json.dumps({k:entry[k] for k in ['width_nm','length_nm','cross_power_mean','max_axis_energy_error','accepted_for_trial']}),flush=True)
    from report_full_library import report
    report(OUT,manifest,entries)

if __name__=='__main__':
    import sys
    if '--yee' in sys.argv:
        YEE=True
        OUT=B/'library_n22_yee_fulljones_20261016'
    main()
