"""Direct rotated-post FDTD compared with analytic full-Jones rotation, on a fixed square lattice."""
from pathlib import Path
import json,time,shutil,hashlib,sys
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
from rotated_material_trial import make_rotated_material,rotate_jones
B=Path(__file__).parent;BASE=B/'library_n22_yee_fulljones_20261016'
GRID=float(sys.argv[1]) if len(sys.argv)>1 else 12.5
assert GRID in [12.5,6.25]
OUT=B/'rotation_n22_20261022'/('dx125' if GRID==12.5 else 'dx625')
CASES=[(100,225,0),(100,225,90),(100,225,45)]
DURATIONS=[400,800,1600,3200,6400]
def write(p,value):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2));q.replace(p)
def namecase(w,l):return f'{w:g}x{l:g}'
def report(entries):
 usable=[r for r in entries if r['accepted_for_trial']]
 write(OUT/'results.json',dict(entries=entries,accepted_count=len(usable)))
 lines=['# n=2.2 direct rotation trial','', '| Shape nm | Angle deg | Converted % | Phase mod 180 deg | Duration fs | Time usable |','|---|---:|---:|---:|---:|---|']
 for r in entries:lines.append(f"| {r['width_nm']:g}x{r['length_nm']:g} | {r['angle_deg']} | {100*r['cross_power_mean']:.4f} | {r['phase_mod_pi_deg']:.4f} | {r['duration_fs']} | {r['accepted_for_trial']} |")
 lines+=['','Direct rotation trial on a fixed square lattice. Time checks are separate from formula agreement and mesh convergence. No chip replacement.']
 (OUT/'REPORT.md').write_text('\n'.join(lines))
def main():
 logger.remove();assert len(psutil.Process().cpu_affinity())==8
 mesh=json.loads((B/'library_n22_newposts_mesh_20261020/MESH_COMPARISON.json').read_text())
 assert len(mesh['checks'])==3 and all(c['mesh_gate_passed'] for c in mesh['checks']), 'Newpost mesh review incomplete'
 OUT.mkdir(parents=True,exist_ok=True)
 write(OUT/'MANIFEST.json',dict(n=2.2,grid_nm=GRID,cases_nm=CASES,durations_fs=DURATIONS,
  rationale=['One representative high-conversion geometry at 0, 90 and 45 degrees; compare directly simulated Jones matrices with R(theta) J(0) R(theta)^T.'],
  acceptance=dict(max_power_change=.005,max_phase_change_deg=2,max_axis_energy_error=.005,no_power_overshoot=True),
  stopping='First passing consecutive checkpoint pair at or beyond 1600fs; maximum 6400fs.',
  mesh_gate=mesh,limitations=['One geometry only.','Binary staircase rotated geometry, then Yee-component average on voxel faces; not conformal subpixel treatment of oblique interfaces.','Square lattice remains fixed: discrepancies can include lattice interactions, not only raster errors.','Assumed constant lossless n=2.2.','No full-chip Maxwell.'],cpu_ids=psutil.Process().cpu_affinity()))
 refs=[];models={}
 for pol in ['x','y']:
  p=OUT/f'reference_{pol}.npz'
  source_ref=(BASE if GRID==12.5 else B/'library_n22_newposts_mesh_20261020')/p.name
  if not p.exists() and source_ref.exists():shutil.copy2(source_ref,p)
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
 for w,l,angle in CASES:
  case=namecase(w,l)+f'_rot{angle:g}';folder=OUT/case;folder.mkdir(exist_ok=True)
  if GRID==12.5 and angle==0:
   for pol in ['x','y']:
    for t in [400,800,1600]:
     src=BASE/namecase(w,l)/f'{pol}_{t}.npz';dst=folder/src.name
     if not dst.exists():shutil.copy2(src,dst)
  if (folder/'entry.json').exists():entries.append(json.loads((folder/'entry.json').read_text()));continue
  states={};starts={}
  for pol in ['x','y']:
   template,cfg,epsilon,step=models[pol]
   inv,mask,meta=make_rotated_material(epsilon('bare'),GRID,w,l,angle)
   if angle==0:assert np.array_equal(inv,staggered_inverse_permittivity(replace_pillar_index(epsilon('pillar',w,l),2.2)))
   if angle==90:assert np.array_equal(inv,staggered_inverse_permittivity(replace_pillar_index(epsilon('pillar',l,w),2.2)))
   write(folder/'RASTER.json',meta)
   if not (folder/'material.npz').exists():np.savez_compressed(folder/'material.npz',occupied=mask,yee_inverse=inv)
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
     state=dict(status='RUNNING',case=case,angle_deg=angle,grid_nm=GRID,axis=pol,time_fs=start*float(cfg.time_step_duration)*1e15,completed_cases=len(entries),total_cases=len(CASES),elapsed_s=time.perf_counter()-tick)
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
  row=dict(samples[-1],width_nm=w,length_nm=l,angle_deg=angle,n=2.2,grid_nm=GRID,temporal_check=temporal,accepted_for_trial=accepted,
   source_folder=str(folder),source_durations_fs=[samples[-2]['duration_fs'],samples[-1]['duration_fs']],mesh_validated=False)
  write(folder/'entry.json',row);entries.append(row);report(entries)
 U=np.array([[1,1],[1j,-1j]])/np.sqrt(2)
 base=next(r for r in entries if r['angle_deg']==0)
 J0=np.array(base['jones_real'])+1j*np.array(base['jones_imag'])
 checks=[]
 for r in entries:
  J=np.array(r['jones_real'])+1j*np.array(r['jones_imag']);pred=rotate_jones(J0,r['angle_deg'])
  C=U.conj().T@J@U;P=U.conj().T@pred@U
  power=float(max(abs(abs(C[1,0])**2-abs(P[1,0])**2),abs(abs(C[0,1])**2-abs(P[0,1])**2)))
  phase=float(max(abs(np.angle(C[1,0]/P[1,0],deg=True)),abs(np.angle(C[0,1]/P[0,1],deg=True))))
  err=float(np.linalg.norm(J-pred)/np.linalg.norm(pred))
  good=bool(base['accepted_for_trial'] and r['accepted_for_trial'] and power<.02 and phase<5)
  checks.append(dict(angle_deg=r['angle_deg'],grid_nm=GRID,converted_power=r['cross_power_mean'],max_rotation_cross_power_error=power,max_rotation_cross_phase_error_deg=phase,matrix_relative_error=err,time_usable=r['accepted_for_trial'],formula_agrees_at_declared_tolerance=good if r['angle_deg']!=0 else None))
 result=dict(status='COMPLETE_ROTATION_TRIAL',shape_nm=[100,225],grid_nm=GRID,checks=checks,criteria=dict(max_power_error=.02,max_cross_phase_error_deg=5),limitations=['One geometry only.','0deg is the baseline, not an independent formula check.','90deg tests square-lattice rotational symmetry.','45deg changes orientation relative to a fixed square lattice.','Binary staircase mesh: two-grid comparison required; not conformal subpixel.','No new-post neighbor or whole-chip validation.'])
 write(OUT/'ROTATION_COMPARISON.json',result)
 write(OUT/'STATUS.json',dict(status='COMPLETE_ROTATION_TRIAL',grid_nm=GRID,completed_cases=len(entries),formula_pass_count=sum(c['formula_agrees_at_declared_tolerance'] is True for c in checks)))
 print('ROTATION_COMPLETE '+json.dumps(result),flush=True)

if __name__=='__main__':main()
