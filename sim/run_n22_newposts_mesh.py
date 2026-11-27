"""Exact-geometry 6.25nm checks of accepted gap-fill posts, with adaptive temporal gates."""
from pathlib import Path
import json,time,shutil,hashlib
import numpy as np
import jax
import jax.numpy as jnp
import psutil
from loguru import logger
from run_unitcell import build
from chunked_unitcell import advance,restore_leaves
from material_index_sweep import replace_pillar_index
from yee_material import staggered_inverse_permittivity
from full_jones_metrics import extract_full,compare_full,flux
B=Path(__file__).parent;OUT=B/'library_n22_newposts_mesh_20261020';BASE=B/'library_n22_yee_fulljones_20261016'
CASES=[(75,212.5),(125,237.5),(112.5,250)]
GRID=6.25
DURATIONS=[400,800,1600,3200,6400]
def write(p,value):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2));q.replace(p)
def namecase(w,l):return f'{w:g}x{l:g}'
def report(entries):
 usable=[r for r in entries if r['accepted_for_trial']]
 write(OUT/'results.json',dict(entries=entries,accepted_count=len(usable)))
 lines=['# n=2.2 new-post fine-grid check','', '| Shape nm | Converted % | Phase mod 180 deg | Duration fs | Trial usable |','|---|---:|---:|---:|---|']
 for r in entries:lines.append(f"| {r['width_nm']:g}x{r['length_nm']:g} | {100*r['cross_power_mean']:.4f} | {r['phase_mod_pi_deg']:.4f} | {r['duration_fs']} | {r['accepted_for_trial']} |")
 lines+=['','6.25nm fine-grid run. A separate comparison against the exact same 12.5nm geometries is required. No chip replacement.']
 (OUT/'REPORT.md').write_text('\n'.join(lines))
def main():
 logger.remove();assert len(psutil.Process().cpu_affinity())==8
 mesh=json.loads((B/'library_n22_mesh_spotcheck_20261018/dx833/MESH_COMPARISON.json').read_text())
 assert len(mesh['checks'])==2 and all(c['representative_mesh_gate_passed'] for c in mesh['checks']), 'Gap fill held: representative mesh gate failed'
 OUT.mkdir(exist_ok=True)
 write(OUT/'MANIFEST.json',dict(n=2.2,grid_nm=GRID,cases_nm=CASES,durations_fs=DURATIONS,
  rationale=['Check the three accepted gap-fill geometries on exact-geometry finer grid; all dimensions are integer multiples of 6.25nm.'],
  acceptance=dict(max_power_change=.005,max_phase_change_deg=2,max_axis_energy_error=.005,no_power_overshoot=True),
  stopping='First passing consecutive checkpoint pair at or beyond 1600fs; maximum 6400fs.',
  mesh_gate=mesh,limitations=['Fine-grid and temporal validation evaluated separately.','Assumed constant lossless n=2.2.','No full-chip Maxwell.'],cpu_ids=psutil.Process().cpu_affinity()))
 refs=[];models={}
 for pol in ['x','y']:
  p=OUT/f'reference_{pol}.npz'
  if not p.exists():
   solve,eps,_,_=build(GRID,80,pol)
   uniform=tuple(np.asarray(v) for v in solve(staggered_inverse_permittivity(eps('homogeneous'))))
   bare=tuple(np.asarray(v) for v in solve(staggered_inverse_permittivity(eps('bare'))))
   sinc=flux(uniform[0]);T=flux(bare[1])/sinc;R=-flux(bare[0]-uniform[0])/sinc
   assert abs(T+R-1)<.001 and abs(T-4*1.46/(1+1.46)**2)<.002
   assert float(uniform[3])<1e-4 and float(bare[3])<1e-4
   np.savez_compressed(p,upstream=uniform[0],bare_e=bare[1][0,0,0 if pol=='x' else 1].mean(),bare_T=T,incident_flux=sinc,bare_R=R,bare_transmitted=bare[1])
   del solve,eps,uniform,bare
  refs.append(dict(np.load(p)))
  obj,template,cfg,key,epsilon=build(GRID,6400,pol,return_setup=True)
  def make_step(obj,cfg,key):return jax.jit(lambda a,s,e:advance(a,s,e,obj,cfg,key))
  models[pol]=(template,cfg,epsilon,make_step(obj,cfg,key))
 entries=[];tick=time.perf_counter()
 for w,l in CASES:
  case=namecase(w,l);folder=OUT/case;folder.mkdir(exist_ok=True)
  if (folder/'entry.json').exists():entries.append(json.loads((folder/'entry.json').read_text()));continue
  states={};starts={}
  for pol in ['x','y']:
   template,cfg,epsilon,step=models[pol]
   original=replace_pillar_index(epsilon('pillar',w,l),2.2);inv=staggered_inverse_permittivity(original)
   arrays=template.aset('inv_permittivities',jnp.asarray(inv)).reset();cp=folder/f'checkpoint_{pol}.npz';start=0
   if cp.exists():
    with np.load(cp) as saved:
     assert str(saved['case'])==case and str(saved['axis'])==pol
     leaves,tree=jax.tree.flatten(arrays);arrays=jax.tree.unflatten(tree,restore_leaves(saved,leaves));start=int(saved['step'])
    assert np.array_equal(np.asarray(arrays.inv_permittivities),np.asarray(inv))
   states[pol]=arrays;starts[pol]=start
  samples=[]
  for duration in DURATIONS:
   for pol in ['x','y']:
    snap=folder/f'{pol}_{duration}.npz'
    if snap.exists():continue
    _,cfg,_,step=models[pol];arrays=states[pol];start=starts[pol]
    target=round(duration*1e-15/float(cfg.time_step_duration));assert start<=target
    stride=round(200e-15/float(cfg.time_step_duration))
    while start<target:
     end=min(start+stride,target);_,arrays=step(arrays,jnp.int32(start),jnp.int32(end));jax.block_until_ready(arrays.fields.E);start=end
     state=dict(status='RUNNING',case=case,axis=pol,time_fs=start*float(cfg.time_step_duration)*1e15,completed_cases=len(entries),total_cases=len(CASES),elapsed_s=time.perf_counter()-tick)
     write(OUT/'STATUS.json',state);print('GAPFILL '+json.dumps(state),flush=True)
    np.savez_compressed(snap,**{k:np.asarray(arrays.detector_states[k]['phasor']) for k in ['upstream','transmitted','xz']},tail=float(jnp.max(jnp.abs(arrays.fields.E))))
    leaves,_=jax.tree.flatten(arrays);cp=folder/f'checkpoint_{pol}.npz';temp=folder/f'checkpoint_{pol}.tmp.npz'
    np.savez_compressed(temp,case=case,axis=pol,step=start,**{f'a{i}':np.asarray(v) for i,v in enumerate(leaves)});temp.replace(cp)
    states[pol]=arrays;starts[pol]=start
   runs=[dict(np.load(folder/f'{p}_{duration}.npz')) for p in ['x','y']]
   row=extract_full(runs,refs);row.update(duration_fs=duration,tail_x=float(runs[0]['tail']),tail_y=float(runs[1]['tail']))
   write(folder/f'time{duration}.json',row);samples.append(row)
   if duration>=1600:
    temporal=compare_full(samples[-2],samples[-1]);accepted=bool(temporal['passed'] and not row['raw_power_overshoot'])
    if accepted:break
  row=dict(samples[-1],width_nm=w,length_nm=l,n=2.2,grid_nm=GRID,temporal_check=temporal,accepted_for_trial=accepted,
   source_folder=str(folder),source_durations_fs=[samples[-2]['duration_fs'],samples[-1]['duration_fs']],mesh_validated=False)
  write(folder/'entry.json',row);entries.append(row);report(entries)
 write(OUT/'STATUS.json',dict(status='COMPLETE_NEWPOST_FINE_RUNS',completed_cases=len(entries),accepted_count=sum(e['accepted_for_trial'] for e in entries)))
 coarse=json.loads((B/'library_n22_gapfill_20261018/results.json').read_text())['entries']
 checks=[]
 for fine in entries:
  c=next(r for r in coarse if (r['width_nm'],r['length_nm'])==(fine['width_nm'],fine['length_nm']))
  power=max(abs(c[k]-fine[k]) for k in ['transmission_x','transmission_y','cross_plus_to_minus','cross_minus_to_plus'])
  phase=max(abs((c[k]-fine[k]+180)%360-180) for k in ['phase_x_deg','phase_y_deg'])
  cross=max(abs(complex(fine['jones_real'][0][1],fine['jones_imag'][0][1]))/max(fine['amplitude_y'],1e-30),abs(complex(fine['jones_real'][1][0],fine['jones_imag'][1][0]))/max(fine['amplitude_x'],1e-30))
  checks.append(dict(shape_nm=[fine['width_nm'],fine['length_nm']],coarse_grid_nm=12.5,fine_grid_nm=GRID,max_mesh_power_change=power,max_mesh_phase_change_deg=phase,off_diagonal_relative_amplitude=cross,coarse_converted_power=c['cross_power_mean'],fine_converted_power=fine['cross_power_mean'],fine_time_gate=fine['accepted_for_trial'],mesh_gate_passed=bool(c['accepted_for_trial'] and fine['accepted_for_trial'] and power<.02 and phase<5 and cross<1e-4)))
 result=dict(status='COMPLETE_NEWPOST_MESH_COMPARISON',checks=checks,criteria=dict(max_power_change=.02,max_phase_change_deg=5,off_diagonal_relative_amplitude_max=1e-4),limitations=['Two-grid agreement at declared tolerance, not asymptotic convergence proof.','No rotated-post or neighbor validation.','No production chip replacement.'])
 write(OUT/'MESH_COMPARISON.json',result)
 write(OUT/'STATUS.json',dict(status='COMPLETE_NEWPOST_MESH_COMPARISON',completed_cases=len(entries),mesh_pass_count=sum(c['mesh_gate_passed'] for c in checks)))
 print('NEWPOST_MESH_COMPLETE '+json.dumps(result),flush=True)

if __name__=='__main__':main()
