"""Consolidate time-screened n=2.2 trial entries; never overwrite original trials."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
from full_jones_metrics import extract_full,compare_full
B=Path(__file__).parent;S=B/'library_n22_yee_fulljones_20261016';E=B/'library_n22_time_extension_20261018';O=B/'library_n22_consolidated_20261018';O.mkdir(exist_ok=True)
old=json.loads((S/'entries_progress.json').read_text());extended=json.loads((E/'results.json').read_text());ex={(x['width_nm'],x['length_nm']):x for x in extended}
refs=[dict(np.load(S/f'reference_{p}.npz')) for p in ['x','y']];entries=[];checks=[]
for row in old:
 w,l=row['width_nm'],row['length_nm'];key=(w,l);folder=(E if key in ex else S)/f'{w}x{l}';times=[3200,6400] if key in ex else [800,1600];samples=[]
 for t in times:
  runs=[dict(np.load(folder/f'{p}_{t}.npz')) for p in ['x','y']];q=extract_full(runs,refs);q.update(duration_fs=t,tail_x=float(runs[0]['tail']),tail_y=float(runs[1]['tail']));samples.append(q)
 c=compare_full(*samples);q=samples[-1];q.update(width_nm=w,length_nm=l,n=2.2,grid_nm=12.5,temporal_check=c,accepted_for_trial=bool(c['passed'] and not q['raw_power_overshoot']),source_folder=str(folder),source_durations_fs=times)
 source=(ex[key]['samples'][-1] if key in ex else row)
 err=max(abs(q[k]-source[k]) for k in ['cross_power_mean','phase_x_deg','phase_y_deg','max_axis_energy_error'])
 assert err<1e-8,(key,err);assert q['accepted_for_trial'];entries.append(q);checks.append(dict(shape_nm=key,max_recomputed_metric_error=err))
ph=np.sort([r['phase_mod_pi_deg'] for r in entries if r['cross_power_mean']>=.7]);gaps=np.diff(np.r_[ph,ph[0]+180]);idx=int(np.argmax(gaps))
coverage=dict(threshold=.7,count=len(ph),largest_gap_mod_pi_deg=float(gaps[idx]),gap_start_deg=float(ph[idx]),gap_end_unwrapped_deg=float(ph[idx]+gaps[idx]))
result=dict(status='TIME_SCREENED_TRIAL_NOT_MESH_VALIDATED',entries=entries,accepted_count=len(entries),coverage=coverage,limitations=['Constant assumed lossless n=2.2.','Separate source snapshot recomputation is not an independent Maxwell solver.','Only pilot geometry had previous second-grid checks.','No production chip replacement; no neighbor verification.'])
(O/'library.json').write_text(json.dumps(result,indent=2));(O/'VERIFICATION.json').write_text(json.dumps(dict(status='PASS_RECOMPUTED_RAW_METRICS',checks=checks),indent=2))
with (O/'library.csv').open('w',newline='') as f:
 fields=['width_nm','length_nm','cross_power_mean','phase_mod_pi_deg','max_axis_energy_error','duration_fs','accepted_for_trial'];wr=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');wr.writeheader();wr.writerows(entries)
lines=['# Consolidated n=2.2 time-screened trial','',f'Accepted for trial: {len(entries)}/9. Raw snapshots recomputed.',f'Largest phase gap for converted power >=70%: {coverage["largest_gap_mod_pi_deg"]:.2f} deg.','', '| Shape nm | Converted % | Phase modulo 180 deg | Duration fs |','|---|---:|---:|---:|']
for r in entries:lines.append(f"| {r['width_nm']}x{r['length_nm']} | {100*r['cross_power_mean']:.3f} | {r['phase_mod_pi_deg']:.3f} | {r['duration_fs']} |")
lines+=['','Trial library only; mesh convergence and phase completeness remain unresolved. Original datasets unchanged.']
(O/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(coverage));print('9/9 consolidated, raw metric checks passed')
