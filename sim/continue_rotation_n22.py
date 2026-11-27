"""Sequential direct-rotation audit; never changes production library or chip files."""
from pathlib import Path
import os,sys,json,time,subprocess,traceback,hashlib
from datetime import datetime,timezone
B=Path(__file__).parent;OUT=B/'rotation_n22_20261022';OUT.mkdir(exist_ok=True)
def write(path,value):
 p=path.with_suffix('.tmp');p.write_text(json.dumps(value,indent=2));p.replace(path)
def state(stage,**kw):
 d=dict(stage=stage,worker_pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),**kw);write(OUT/'STATUS.json',d);print(json.dumps(d),flush=True)
def run_grid(grid):
 tag='dx125' if grid==12.5 else 'dx625';finished=OUT/tag/'ROTATION_COMPARISON.json'
 if finished.exists():return
 state('RUNNING_ROTATION_GRID',grid_nm=grid)
 with (OUT/f'{tag}.log').open('a',encoding='utf-8') as f:
  p=subprocess.Popen([sys.executable,'-u','cpu8_runner.py','run_rotation_n22_trial.py',str(grid)],cwd=B,stdout=f,stderr=subprocess.STDOUT)
  write(OUT/'ACTIVE_CHILD.json',dict(pid=p.pid,grid_nm=grid,log=str(OUT/f'{tag}.log')))
  while p.poll() is None:
   if (OUT/'STOP_REQUESTED').exists():p.terminate();p.wait();raise RuntimeError('STOP_REQUESTED marker')
   time.sleep(5)
  if p.returncode:raise RuntimeError(f'Grid {grid} failed: exit {p.returncode}; see {tag}.log')
 if not finished.exists():raise RuntimeError('Missing rotation comparison output')
def summarize():
 import numpy as np
 from full_jones_metrics import extract_full
 from rotated_material_trial import rotate_jones
 U=np.array([[1,1],[1j,-1j]])/np.sqrt(2)
 allrows={};reports=[];verifications=[]
 for label in ['dx125','dx625']:
  folder=OUT/label;entries=json.loads((folder/'results.json').read_text())['entries'];allrows[label]=entries
  refs=[dict(np.load(folder/f'reference_{pol}.npz')) for pol in ['x','y']]
  for r in entries:
   case=Path(r['source_folder']);t=r['duration_fs'];runs=[dict(np.load(case/f'{pol}_{t}.npz')) for pol in ['x','y']]
   raw=extract_full(runs,refs);delta=max(abs(raw[k]-r[k]) for k in ['cross_power_mean','max_axis_energy_error','phase_mod_pi_deg']);assert delta<1e-8
   verifications.append(dict(grid=label,angle=r['angle_deg'],raw_metric_error=delta))
  reports.append(json.loads((folder/'ROTATION_COMPARISON.json').read_text()))
 checks=[]
 for angle in [0,90,45]:
  c=next(r for r in allrows['dx125'] if r['angle_deg']==angle);f=next(r for r in allrows['dx625'] if r['angle_deg']==angle)
  C=U.conj().T@(np.array(c['jones_real'])+1j*np.array(c['jones_imag']))@U;F=U.conj().T@(np.array(f['jones_real'])+1j*np.array(f['jones_imag']))@U
  phase=float(max(abs(np.angle(F[1,0]/C[1,0],deg=True)),abs(np.angle(F[0,1]/C[0,1],deg=True))))
  power=float(max(abs(abs(F[1,0])**2-abs(C[1,0])**2),abs(abs(F[0,1])**2-abs(C[0,1])**2)))
  checks.append(dict(angle_deg=angle,max_cross_power_change=power,max_cross_phase_change_deg=phase,both_temporal_gates=bool(c['accepted_for_trial'] and f['accepted_for_trial']),mesh_agrees_at_declared_tolerance=bool(c['accepted_for_trial'] and f['accepted_for_trial'] and power<.02 and phase<5)))
 result=dict(status='COMPLETE_ROTATION_AUDIT',shape_nm=[100,225],per_grid=reports,mesh_checks=checks,raw_verification=verifications,
  limitations=['Only one geometry and three angles.','At 45deg the square lattice does not rotate with the post: discrepancies may include lattice interactions.','Both grids use staircase representations and voxel-face Yee averages, not conformal rotated subpixel treatment.','No arbitrary-angle, neighbor or whole-chip validation.','Source data and original chip unchanged.'])
 write(OUT/'RESULTS.json',result)
 lines=['# Direct-rotation audit: n=2.2, 100x225 nm','', '| Grid nm | Angle deg | Converted % | Formula power error pp | Formula cross phase error deg | Time gate | Formula gate |','|---|---:|---:|---:|---:|---|---|']
 for report in reports:
  for r in report['checks']:lines.append(f"| {r['grid_nm']} | {r['angle_deg']} | {100*r['converted_power']:.4f} | {100*r['max_rotation_cross_power_error']:.4f} | {r['max_rotation_cross_phase_error_deg']:.4f} | {r['time_usable']} | {r['formula_agrees_at_declared_tolerance']} |")
 lines+=['','0deg is a baseline, not an independent formula check. 90deg tests square-lattice symmetry.','', '| Angle deg | Mesh power change pp | Mesh cross phase change deg | Mesh gate |','|---|---:|---:|---|']
 for r in checks:lines.append(f"| {r['angle_deg']} | {100*r['max_cross_power_change']:.4f} | {r['max_cross_phase_change_deg']:.4f} | {r['mesh_agrees_at_declared_tolerance']} |")
 lines+=['',*result['limitations']];(OUT/'REPORT.md').write_text('\n'.join(lines))
 return result

def main():
 protected=[B/'phase_library.json',B/'mapped_dhpsf/pillar_layout.csv',B/'full_chip_sim_v2/results.json',B/'library_n22_longrun_20261018/expanded_trial_library.json']
 before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected};write(OUT/'PROTECTED_HASHES.json',before)
 try:
  run_grid(12.5);run_grid(6.25);state('ANALYZING');result=summarize()
  preserved={str(p):hashlib.sha256(p.read_bytes()).hexdigest()==before[str(p)] for p in protected};assert all(preserved.values());write(OUT/'PROTECTED_VERIFICATION.json',preserved)
  state('COMPLETE_ROTATION_AUDIT',mesh_pass_count=sum(r['mesh_agrees_at_declared_tolerance'] for r in result['mesh_checks']))
 except Exception as e:
  state('FAILED',error=str(e));(OUT/'ERROR.txt').write_text(traceback.format_exc());raise
if __name__=='__main__':main()
