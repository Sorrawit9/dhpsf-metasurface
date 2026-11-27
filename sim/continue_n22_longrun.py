"""Continue n=2.2 validation and bounded phase-gap exploration sequentially.
Keeps all production n=2 files unchanged. Does not certify untested geometries.
"""
from pathlib import Path
import os,sys,time,json,hashlib,subprocess,traceback
import psutil
B=Path(__file__).parent;OUT=B/'library_n22_longrun_20261018';OUT.mkdir(exist_ok=True)
START=time.time();STOP=OUT/'STOP_REQUESTED';LOCK=OUT/'worker.lock'
def write(p,v):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2));q.replace(p)
def status(stage,**kw):
 v=dict(stage=stage,worker_pid=os.getpid(),elapsed_s=time.time()-START,updated_unix=time.time(),**kw);write(OUT/'STATUS.json',v);print(json.dumps(v),flush=True)
def stopcheck():
 if STOP.exists():raise RuntimeError('Stopped by STOP_REQUESTED marker')
def running(script):
 found=[]
 for p in psutil.process_iter(['pid','cmdline']):
  try:
   args=p.info['cmdline'] or []
   if any(Path(a).name==script for a in args):found.append(p.info['pid'])
  except (psutil.AccessDenied,psutil.NoSuchProcess):pass
 return found

def run(script,args=(),stage=None):
 stopcheck();stage=stage or script
 log=OUT/(Path(script).stem+'.log')
 status(stage,log=str(log))
 with log.open('a',encoding='utf-8') as f:
  p=subprocess.Popen([sys.executable,'-u','cpu8_runner.py',script,*map(str,args)],cwd=B,stdout=f,stderr=subprocess.STDOUT)
  write(OUT/'ACTIVE_CHILD.json',dict(pid=p.pid,script=script,log=str(log)))
  while p.poll() is None:
   if STOP.exists():p.terminate();p.wait();stopcheck()
   time.sleep(5)
  if p.returncode:raise RuntimeError(f'{script} failed with exit {p.returncode}; see {log}')

def raw_verify(entries):
 import numpy as np
 from full_jones_metrics import extract_full,compare_full
 refs=[dict(np.load(B/'library_n22_yee_fulljones_20261016'/f'reference_{p}.npz')) for p in ['x','y']]
 checks=[]
 for e in entries:
  samples=[];folder=Path(e['source_folder'])
  for t in e['source_durations_fs']:
   runs=[dict(np.load(folder/f'{p}_{t}.npz')) for p in ['x','y']];samples.append(extract_full(runs,refs))
  final=samples[-1];delta=max(abs(final[k]-e[k]) for k in ['cross_power_mean','phase_mod_pi_deg','max_axis_energy_error'])
  assert delta<1e-8
  comp=compare_full(*samples);accepted=bool(comp['passed'] and not final['raw_power_overshoot']);assert accepted==e['accepted_for_trial']
  checks.append(dict(shape_nm=[e['width_nm'],e['length_nm']],metric_error=delta,accepted=accepted))
 return checks

def summarize_expansion():
 import numpy as np
 base=json.loads((B/'library_n22_consolidated_20261018/library.json').read_text())['entries']
 extra=json.loads((B/'library_n22_gapfill_20261018/results.json').read_text())['entries']
 combined=base+extra;checks=raw_verify(combined);usable=[e for e in combined if e['accepted_for_trial']]
 ph=np.sort([e['phase_mod_pi_deg'] for e in usable if e['cross_power_mean']>=.7]);gap=float(np.diff(np.r_[ph,ph[0]+180]).max())
 result=dict(status='EXPANDED_COARSE_TRIAL',entries=combined,accepted_count=len(usable),
  coverage=dict(min_cross_power=.7,count=len(ph),largest_gap_mod_pi_deg=gap),
  limitations=['Added posts are single-grid trials; representative old-post checks do not establish convergence for new shapes.','No production chip update.','No neighbor coupling validation.'])
 write(OUT/'expanded_trial_library.json',result);write(OUT/'RAW_VERIFICATION.json',dict(status='PASS_RECOMPUTED_RAW_METRICS_AND_LABELS',checks=checks))
 return result

def main():
 if LOCK.exists():
  old=json.loads(LOCK.read_text());pid=old['pid']
  if psutil.pid_exists(pid):raise RuntimeError(f'Worker lock held by PID {pid}')
 fd=os.open(LOCK,os.O_WRONLY|os.O_CREAT|os.O_EXCL) if not LOCK.exists() else None
 if fd is None:LOCK.unlink();fd=os.open(LOCK,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
 with os.fdopen(fd,'w') as f:json.dump(dict(pid=os.getpid(),started=START),f)
 protected=[B/'phase_library.json',B/'mapped_dhpsf/pillar_layout.csv',B/'full_chip_sim_v2/results.json',B/'library_n22_consolidated_20261018/library.json']
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
 write(OUT/'PLAN.json',dict(stages=['Wait for active 8.33nm mesh checks','If failed: one 6.25nm representative diagnosis then report unresolved coarse validation','If passed: four bounded coarse phase-gap candidates','Verify raw metrics; compare baseline and expanded single-aperture PSFs'],
  production_files_sha256=hashes,max_new_gapfill_geometries=4,max_refinement_cases=1,started_unix=START))
 try:
  mesh=B/'library_n22_mesh_spotcheck_20261018/dx833/MESH_COMPARISON.json'
  wait_started=time.time()
  while not mesh.exists():
   stopcheck()
   if time.time()-wait_started>21600:raise RuntimeError('Mesh output not available after 6h; no duplicate simulation launched')
   state=B/'library_n22_mesh_spotcheck_20261018/dx833/STATUS.json'
   if state.exists():
    age=time.time()-state.stat().st_mtime
    latest=json.loads(state.read_text())
    status('WAITING_FOR_ACTIVE_MESH_SESSION',latest_mesh=latest,status_age_s=age)
    if age>2700:raise RuntimeError('Mesh status unchanged for 45min; no duplicate run launched. Inspect active session.')
   else:status('WAITING_FOR_ACTIVE_MESH_SESSION')
   time.sleep(30)
  m=json.loads(mesh.read_text());write(OUT/'MESH_GATE.json',m)
  if not all(c['representative_mesh_gate_passed'] for c in m['checks']):
   refinement=B/'library_n22_mesh_refinement_20261018/dx625/MESH_COMPARISON.json'
   if not refinement.exists():run('run_n22_mesh_refinement.py',['--durations',800,1600,3200,6400],stage='FINER_DIAGNOSIS_OF_FAILED_REPRESENTATIVE')
   write(OUT/'REFINEMENT_DIAGNOSIS.json',json.loads(refinement.read_text()))
   status('VALIDATION_REVIEW_REQUIRED',reason='Original coarse-to-fine representative gate failed; one extra refinement completed; gap fill withheld')
   (OUT/'REPORT.md').write_text('# Long run: coarse validation unresolved\n\nThe 8.33nm representative gate failed. A 6.25nm diagnosis was run for one failed shape.\nSee MESH_GATE.json and REFINEMENT_DIAGNOSIS.json. No gap-fill candidates run; no production files changed.\n')
  else:
   gap=B/'library_n22_gapfill_20261018/STATUS.json'
   if not gap.exists() or json.loads(gap.read_text()).get('status')!='COMPLETE_GAPFILL_TRIAL':run('run_n22_gapfill.py',stage='RUNNING_FOUR_GAPFILL_CANDIDATES')
   status('VERIFYING_EXPANDED_TRIAL');expanded=summarize_expansion()
   run('evaluate_n22_trial_lens.py',stage='COMPARING_DIAGNOSTIC_LENS_PSFS')
   lens=json.loads((OUT/'LENS_COMPARISON.json').read_text());oldgap=json.loads((B/'library_n22_consolidated_20261018/library.json').read_text())['coverage']['largest_gap_mod_pi_deg']
   lines=['# Long run results','',f"Accepted coarse trial entries: {expanded['accepted_count']} / {len(expanded['entries'])}",f"Largest phase gap (conversion >=70%): {oldgap:.3f} -> {expanded['coverage']['largest_gap_mod_pi_deg']:.3f} deg.",'','Raw fields and labels recomputed. Old-chip files unchanged.','', '| Dataset | Channel | Phase RMS deg | Co leakage % | Fixed ideal lobe / incident % |','|---|---|---:|---:|---:|']
   for report in lens:
    for r in report['metrics']:lines.append(f"| {report['name']} | {r['channel_label']} | {r['phase_rms_deg']:.3f} | {100*r['co_leakage']:.3f} | {100*r['fixed_ideal_main_lobe_fraction']:.3f} |")
   lines+=['','New candidates still need their own mesh checks. Diagnostic lens results use local rotated Jones response and scalar propagation; no whole-chip Maxwell or fabricated-device claim.']
   (OUT/'REPORT.md').write_text('\n'.join(lines));status('COMPLETE_BOUNDED_TRIAL_WORKFLOW',accepted_count=expanded['accepted_count'],phase_gap_deg=expanded['coverage']['largest_gap_mod_pi_deg'])
  verified={str(p):hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p)] for p in protected};assert all(verified.values());write(OUT/'PROTECTED_FILES_VERIFICATION.json',verified)
 except Exception as e:
  status('FAILED',error=str(e));(OUT/'ERROR.txt').write_text(traceback.format_exc());raise
 finally:
  if LOCK.exists() and json.loads(LOCK.read_text()).get('pid')==os.getpid():LOCK.unlink()
if __name__=='__main__':main()
