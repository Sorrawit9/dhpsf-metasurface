from pathlib import Path
import json
import numpy as np
B=Path(__file__).parent
r=json.loads((B/'local_repairs_round2/fdtd/results.json').read_text())
assert len(r['cases'])==6
assert all(x['passes_energy'] and x['resolved'] for x in r['cases'])
s=r['sites'][0]
b=next(x for x in s['comparisons'] if x['proposal']=='baseline')
w=next(x for x in s['comparisons'] if x['proposal']==s['selected_proposal'])
assert w['valid'] and w['nonworsening_both_inputs'] and s['improves_both_input_average']
g0=np.load(B/'mapped_dhpsf/mapped_geometry.npz');g1=np.load(B/'repaired_layout/geometry.npz');g2=np.load(B/'repaired_layout_round2/geometry.npz')
assert np.array_equal(g1['aperture'],g2['aperture'])
old=g1['library_id']!=g0['library_id'];new=g2['library_id']!=g1['library_id']
assert int(old.sum())==2 and int(new.sum())==1
assert np.array_equal(g1['library_id'][old],g2['library_id'][old])
assert np.array_equal(g1['rotation_rad'][old],g2['rotation_rad'][old])
assert int((g2['library_id']!=g0['library_id']).sum())==3
cpu=json.loads((B/'cpu4_runtime.json').read_text());assert cpu['allowed_cpu_ids']==[0,1,2,3] and cpu['affinity_verified']
reduction=100*(1-w['joint_target_error']/b['joint_target_error'])
v={'status':'PASS','validated_cases':6,'cpu_cores':4,'new_changed_pillars':1,'total_changed_pillars':3,'target_squared_complex_error_reduction_percent':reduction,'previous_changes_preserved':True}
(B/'local_repairs_round2/verification.json').write_text(json.dumps(v,indent=2),encoding='utf-8')
(B/'local_repairs_round2/STATUS.txt').write_text('COMPLETE: 4-core round. Both-input local repair verified. Exported repaired_layout_round2; earlier two changes preserved.',encoding='utf-8')
report=f'''# Local repair round 2

CPU affinity: four cores (0-3), enforced before JAX initialization.

Center pair: replace the 137.5 x 250 nm pillar at (0,0) micrometres with a 62.5 x 262.5 nm pillar. Rotation is selected for the two target channels.

Mean squared complex-field target error: {b['joint_target_error']:.6f} -> {w['joint_target_error']:.6f}, a {reduction:.2f}% reduction. Both circular inputs improve. All six baseline/candidate cases pass energy and settling criteria. Baseline L required 1600 fs; candidates passed at 400 fs. Baseline R reused the completed audit.

Export: ../repaired_layout_round2/pillar_layout.csv. Three changed pillars relative to the original draft; the previous two are preserved exactly.

Scope: periodic two-pillar Maxwell simulation at 12.5 nm grid with assumed lossless material indices. Error includes amplitude and phase. This is not a whole-lens efficiency or experimental validation. No new full-lens PSF run was performed in this round.
'''
(B/'local_repairs_round2/REPORT.md').write_text(report,encoding='utf-8')
print(json.dumps(v))
