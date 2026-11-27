"""Check exported results, physical normalization and stage coverage."""
from pathlib import Path
import json,csv
import numpy as np

BASE=Path(__file__).parent
audit=json.loads((BASE/'neighbor_audit/results.json').read_text())
repair=json.loads((BASE/'local_repairs/fdtd/results.json').read_text())
layout=json.loads((BASE/'repaired_layout/results.json').read_text())
wave=json.loads((BASE/'wavefront_test/repaired/results.json').read_text())
cpu=json.loads((BASE/'cpu8_runtime.json').read_text())
assert len(audit['cases'])==10 and not audit['unresolved']
assert all(r['passes_energy'] and abs(r['energy_balance']-1)<.005 for r in audit['cases'])
assert len(repair['cases'])==12
assert all(r['passes_energy'] and r.get('resolved',False) for r in repair['cases'])
assert all(abs(r['field_power_vs_flux_error'])<.005 for r in repair['cases'])
for site in repair['sites']:
    baseline=next(c for c in site['comparisons'] if c['proposal']=='baseline')
    best=next(c for c in site['comparisons'] if c['proposal']==site['selected_proposal'])
    assert best['valid'] and best['nonworsening_both_inputs'] and site['improves_both_input_average']
    assert best['joint_target_error']<baseline['joint_target_error']-.005
    assert all(best['target_error_by_hand'][h]<baseline['target_error_by_hand'][h] for h in ['1','-1'])
rows=list(csv.DictReader((BASE/'repaired_layout/pillar_layout.csv').open()))
assert len(rows)==layout['pillar_count']==41073 and layout['changed_pillars']==2
assert all(60<=float(r['width_nm'])<=270 and 60<=float(r['length_nm'])<=270 and 0<=float(r['rotation_deg'])<180 for r in rows)
g=np.load(BASE/'repaired_layout/geometry.npz');old=np.load(BASE/'mapped_dhpsf/mapped_geometry.npz')
assert np.array_equal(g['aperture'],old['aperture'])
assert np.sum(g['library_id']!=old['library_id'])==2
assert len(wave['cases'])==30 and len(wave['camera_cases'])==30
assert wave['curvature_cases_with_two_lobes']==16 and wave['unfiltered_curvature_cases_with_two_lobes']==16
assert wave['max_tilt_shift_error_um']<.2 and wave['unfiltered_max_tilt_shift_error_um']<.2
for ch in ['LCP','RCP']:
    lookup={r['name']:r for r in wave['cases'] if r['channel']==ch}
    assert np.linalg.norm(np.array(lookup['tilt_x_1']['shift_um'])-[8.202630025623,0])<.2
    assert lookup['curvature_R_-8mm']['rotation_from_flat_deg']>0
    assert lookup['curvature_R_8mm']['rotation_from_flat_deg']<0
assert cpu['affinity_verified'] and len(cpu['allowed_cpu_ids'])==8
assert all((BASE/p).exists() for p in ['stage3_summary/REPORT.md','stage3_summary/local_repair_comparison.png',
                                     'neighbor_audit/spatial_audit.png','wavefront_test/repaired/camera_wavefront_psfs.png',
                                     'wavefront_test/repaired/calibration_curves.png'])
summary=dict(status='PASS',audit_sites=10,both_input_repair_cases=12,changed_pillars=2,
             forward_wavefront_cases=30,unfiltered_intensity_cases=30,cpu_affinity_count=8,
             scope='Prototype through stage3: sparse local Maxwell corrections plus Jones/Fresnel forward tests.')
(BASE/'stage3_summary/verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
