"""Record the final fine-grid screening outcome without modifying chip inputs."""
from pathlib import Path
import json,time,os
B=Path(__file__).parent;F=B/'library_n22_newposts_mesh_20261020';O=B/'library_n22_newposts_mesh_review_20261020';O.mkdir(exist_ok=True)
start=time.time();target=F/'MESH_COMPARISON.json'
while not target.exists():
 if time.time()-start>24*3600:raise RuntimeError('Fine-grid output not available within 24h; no duplicate run launched')
 (O/'STATUS.json').write_text(json.dumps(dict(stage='WAITING_FOR_FINE_RUNS',worker_pid=os.getpid(),elapsed_s=time.time()-start),indent=2))
 time.sleep(30)
d=json.loads(target.read_text());coarse=json.loads((B/'library_n22_longrun_20261018/expanded_trial_library.json').read_text())
checks={tuple(r['shape_nm']):r for r in d['checks']}
for r in coarse['entries']:
 key=(r['width_nm'],r['length_nm'])
 if key in checks:r['newpost_two_grid_check']=checks[key];r['mesh_screened_at_declared_tolerance']=checks[key]['mesh_gate_passed']
coarse['status']='COARSE_TRIAL_WITH_NEWPOST_MESH_FLAGS'
coarse['limitations']+=['Newpost mesh flags recorded separately. Original coefficients retained; no whole-library convergence claim.']
(O/'library_with_mesh_flags.json').write_text(json.dumps(coarse,indent=2))
lines=['# Mesh checks of new gap-fill posts','', '| Shape nm | Max conversion/transmission change pp | Max phase change deg | Fine time gate | Two-grid gate |','|---|---:|---:|---|---|']
for r in d['checks']:lines.append(f"| {r['shape_nm']} | {100*r['max_mesh_power_change']:.4f} | {r['max_mesh_phase_change_deg']:.4f} | {r['fine_time_gate']} | {r['mesh_gate_passed']} |")
lines+=['','No production library replaced. Unchecked original geometries still need mesh checks; the failed 100x212.5 candidate remains excluded. Neighbor and rotated-geometry validation remain outstanding.']
(O/'REPORT.md').write_text('\n'.join(lines));(O/'STATUS.json').write_text(json.dumps(dict(stage='COMPLETE_NEWPOST_MESH_REVIEW',mesh_pass_count=sum(r['mesh_gate_passed'] for r in d['checks'])),indent=2))
print('NEWPOST_REVIEW_COMPLETE',flush=True)
