"""Fine-grid spot checks of consolidated n=2.2 trial; separate outputs."""
from pathlib import Path
import argparse,json,time
import numpy as np
import jax
import jax.numpy as jnp
import psutil
from loguru import logger
from run_unitcell import build
from chunked_unitcell import advance,restore_leaves
from material_index_sweep import replace_pillar_index
from yee_material import staggered_inverse_permittivity
from full_jones_metrics import flux,extract_full,compare_full

B=Path(__file__).parent

def make_step(obj,cfg,key):return jax.jit(lambda a,s,e:advance(a,s,e,obj,cfg,key))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--grid833',action='store_true')
    parser.add_argument('--case',choices=['both','square','rect'],default='both')
    parser.add_argument('--durations',type=int,nargs='+',default=[400]);args=parser.parse_args()
    dx=6.25;label='dx625'
    out=B/'library_n22_mesh_refinement_20261018'/label;out.mkdir(parents=True,exist_ok=True)
    assert len(psutil.Process().cpu_affinity())==8
    assert all(0<t<=6400 for t in args.durations)
    logger.remove()
    manifest=dict(grid_nm=dx,n=2.2,method='Tangential dual-cell epsilon averaging onto each electric Yee component.',
        restrictions='Axis-aligned cell-edge-aligned interfaces only; xy periodic, z clamped.',
        source='Normal incidence silica to air',wavelength_nm=532,height_nm=1000,pitch_nm=350,
        square_cross_amplitude_max=1e-4,diagonal_difference_max=.001,energy_error_max=.005,
        max_power_change=.005,max_diagonal_phase_change_deg=2.,cpu_ids=psutil.Process().cpu_affinity(),
        requested_durations_fs=sorted(set(args.durations)),maximum_setup_duration_fs=6400)
    (out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    refs=[];models={}
    for k,pol in enumerate(['x','y']):
        path=out/f'reference_{pol}.npz'
        if not path.exists():
            solve,eps,_,_=build(dx,80,pol)
            uniform=tuple(np.asarray(v) for v in solve(staggered_inverse_permittivity(eps('homogeneous'))))
            bare=tuple(np.asarray(v) for v in solve(staggered_inverse_permittivity(eps('bare'))))
            sinc=flux(uniform[0]);T=flux(bare[1])/sinc;R=-flux(bare[0]-uniform[0])/sinc
            assert abs(T+R-1)<.001 and abs(T-4*1.46/(1+1.46)**2)<.002
            assert float(uniform[3])<1e-4 and float(bare[3])<1e-4
            np.savez_compressed(path,upstream=uniform[0],bare_e=bare[1][0,0,k].mean(),bare_T=T,
                incident_flux=sinc,bare_R=R,bare_transmitted=bare[1])
            print('YEE_REFERENCE '+pol+' '+json.dumps(dict(T=T,R=R)),flush=True)
            del solve,eps,uniform,bare
        refs.append(dict(np.load(path)))
        obj,template,cfg,key,epsilon=build(dx,6400,pol,return_setup=True)
        models[pol]=(template,cfg,epsilon,make_step(obj,cfg,key))
    checks=json.loads((B/'library_n22_mesh_spotcheck_20261018/dx833/MESH_COMPARISON.json').read_text())['checks']
    cases=[tuple(c['shape_nm']) for c in checks if not c['representative_mesh_gate_passed']][:1]
    assert cases, 'No failed representative requiring refinement'
    tick=time.perf_counter();summaries=[]
    for w,l in cases:
        folder=out/f'{w}x{l}';folder.mkdir(exist_ok=True)
        for pol in ['x','y']:
            template,cfg,epsilon,step=models[pol]
            inv=replace_pillar_index(epsilon('pillar',w,l),2.2)
            mapped=staggered_inverse_permittivity(inv)
            np.savez_compressed(folder/'material.npz',original_inverse=inv,yee_inverse=mapped)
            arrays=template.aset('inv_permittivities',jnp.asarray(mapped)).reset();start=0
            checkpoint=folder/f'checkpoint_{pol}.npz'
            if checkpoint.exists():
                with np.load(checkpoint) as saved:
                    leaves,structure=jax.tree.flatten(arrays)
                    restored=restore_leaves(saved,leaves)
                    arrays=jax.tree.unflatten(structure,restored);start=int(saved['step'])
            for duration in sorted(set(args.durations)):
                path=folder/f'{pol}_{duration}.npz'
                if path.exists():continue
                target=round(duration*1e-15/float(cfg.time_step_duration));assert start<=target
                stride=round((100 if dx==12.5 else 50)*1e-15/float(cfg.time_step_duration))
                while start<target:
                    end=min(start+stride,target)
                    _,arrays=step(arrays,jnp.int32(start),jnp.int32(end));jax.block_until_ready(arrays.fields.E);start=end
                    progress=dict(shape=[w,l],axis=pol,time_fs=start*float(cfg.time_step_duration)*1e15,
                        target_fs=duration,elapsed_s=time.perf_counter()-tick,grid_nm=dx)
                    (out/'STATUS.json').write_text(json.dumps(progress,indent=2))
                    print('YEE_PROGRESS '+json.dumps(progress),flush=True)
                np.savez_compressed(path,**{k:np.asarray(arrays.detector_states[k]['phasor']) for k in ['upstream','transmitted','xz']},
                    tail=float(jnp.max(jnp.abs(arrays.fields.E))))
                leaves,_=jax.tree.flatten(arrays)
                np.savez_compressed(folder/f'checkpoint_{pol}.tmp.npz',step=start,
                    **{f'a{i}':np.asarray(value) for i,value in enumerate(leaves)})
                (folder/f'checkpoint_{pol}.tmp.npz').replace(checkpoint)
        rows=[]
        for duration in sorted(set(args.durations)):
            runs=[dict(np.load(folder/f'{pol}_{duration}.npz')) for pol in ['x','y']]
            row=extract_full(runs,refs)
            J=np.array(row['jones_real'])+1j*np.array(row['jones_imag'])
            cross=float(max(abs(J[0,1])/abs(J[1,1]),abs(J[1,0])/abs(J[0,0])))
            diag=float(abs(J[0,0]-J[1,1])/max(abs(J[0,0]),abs(J[1,1])))
            row.update(width_nm=w,length_nm=l,grid_nm=dx,duration_fs=duration,
                relative_cross_amplitude=cross,relative_diagonal_difference=diag,
                symmetry_pass=cross<1e-4 and ((w!=l) or diag<.001),
                final_max_e_x=float(runs[0]['tail']),final_max_e_y=float(runs[1]['tail']))
            (folder/f'time{duration}.json').write_text(json.dumps(row,indent=2));rows.append(row)
            print('YEE_RESULT '+json.dumps({k:row[k] for k in ['width_nm','length_nm','duration_fs','cross_power_mean','max_axis_energy_error','relative_cross_amplitude','symmetry_pass']}),flush=True)
        summary=dict(shape=[w,l],last=rows[-1],temporal=compare_full(rows[-2],rows[-1]) if len(rows)>1 else None)
        (folder/'SUMMARY.json').write_text(json.dumps(summary,indent=2));summaries.append(summary)
    (out/'LAST_RUN.json').write_text(json.dumps(summaries,indent=2))
    (out/'STATUS.json').write_text(json.dumps(dict(status='COMPLETE_SPOTCHECK_RUNS',cases_nm=cases,requested_durations_fs=args.durations),indent=2))
    coarse=[s['last'] for s in json.loads((B/'library_n22_mesh_spotcheck_20261018/dx833/LAST_RUN.json').read_text())]
    checks=[]
    for summary in summaries:
        w,l=summary['shape'];c=next(r for r in coarse if (r['width_nm'],r['length_nm'])==(w,l));f=summary['last']
        power=max(abs(c[k]-f[k]) for k in ['transmission_x','transmission_y','cross_plus_to_minus','cross_minus_to_plus'])
        phase=max(abs((c[k]-f[k]+180)%360-180) for k in ['phase_x_deg','phase_y_deg'])
        temporal=summary['temporal']
        checks.append(dict(shape_nm=[w,l],max_mesh_power_change=power,max_mesh_phase_change_deg=phase,
            fine_time_check=temporal,fine_energy_error=f['max_axis_energy_error'],fine_raw_overshoot=f['raw_power_overshoot'],
            coarse_conversion=c['cross_power_mean'],fine_conversion=f['cross_power_mean'],
            representative_mesh_gate_passed=bool(power<.02 and phase<5 and temporal and temporal['passed'] and not f['raw_power_overshoot'])))
    result=dict(status='COMPLETE_REPRESENTATIVE_MESH_COMPARISON',checks=checks,
        criteria=dict(max_mesh_power_change=.02,max_mesh_phase_change_deg=5),
        limitation='One failed representative refined to 6.25nm and compared to 8.33nm; not certification of the coarse library.')
    (out/'MESH_COMPARISON.json').write_text(json.dumps(result,indent=2))
    lines=['# Representative mesh spot checks','', '| Shape | Coarse conversion % | Fine conversion % | Max power change pp | Max phase change deg | Passed |','|---|---:|---:|---:|---:|---|']
    for c in checks:lines.append(f"| {c['shape_nm']} | {100*c['coarse_conversion']:.4f} | {100*c['fine_conversion']:.4f} | {100*c['max_mesh_power_change']:.4f} | {c['max_mesh_phase_change_deg']:.4f} | {c['representative_mesh_gate_passed']} |")
    lines+=['',result['limitation']]
    (out/'REPORT.md').write_text('\n'.join(lines))
    print('MESH_COMPARISON '+json.dumps(result),flush=True)


if __name__=='__main__':main()
