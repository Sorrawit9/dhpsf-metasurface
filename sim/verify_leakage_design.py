"""Verify the improvement claim and retain explicit limits of this iteration."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
from verify_full_chip_v2 import registration
from test_jones_extraction import check
from test_leakage_mapping import check as check_mapping
from finalize_leakage_iteration import signature

B=Path(__file__).parent;ROOT=B/'leakage_search_20261015';D=ROOT/'design';A=ROOT/'design_edge_energy'

def main():
    check();check_mapping();outcome=json.loads((ROOT/'FINAL_RESULTS.json').read_text());lib=json.loads((ROOT/'validated_library.json').read_text())
    assert outcome['status']=='IMPROVED_OPTICAL_MODEL'
    assert outcome['final_screening_complete']
    assert outcome['selected_physical_signature']==signature(lib)==signature(json.loads((D/'library.json').read_text()))
    assert signature(json.loads((D/'library_used_during_simulation.json').read_text()))==signature(lib)
    assert outcome['latest_validation_sha256']==hashlib.sha256((ROOT/'validated_library.json').read_bytes()).hexdigest()
    calibration=json.loads((ROOT/'source_calibration.json').read_text());assert calibration['passes'] and calibration['co_pass']
    assert lib['accepted_additions'] and all(r['validation']['temporal_pass'] and r['validation']['finer_grid_pass'] for r in lib['accepted_additions'])
    for r in outcome['comparison']:
        assert r['useful_gain_percentage_points']>.1 and r['leakage_change_percentage_points']<-.1,r
    before=json.loads((B/'chip_edge_energy_audit/results.json').read_text());after=json.loads((A/'results.json').read_text())
    assert before['complete_apertures_measured']==after['complete_apertures_measured']==613
    assert before['definition']==after['definition'],'Energy metric changed; improvement comparison would be invalid'
    assert before['source_camera_sha256']==hashlib.sha256((B/'full_chip_sim_v2/camera_tilt_0.npz').read_bytes()).hexdigest()
    assert after['registration_flags']==0
    for row in outcome['PSF_shape_screen']:
        assert row['p95_abs_rotation_from_ideal_deg']<1 and row['p95_template_rmse_fraction_of_peak']<.02
    for r in after['region_summaries']:
        assert r['p95_abs_differential_rotation_deg']<1,r
    runtime=json.loads((D/'cpu_runtime.json').read_text());assert runtime['allowed_cpu_ids']==[0,1,2,3]
    g=np.load(D/'effective_chip_pupil.npz');assert g['library_id'].shape==(4114,4114)
    assert g['library_id'].max()<len(lib['library'])
    results=json.loads((D/'results.json').read_text());assert len(results['probes'])==9
    for r in results['probes']:
        assert 0<r['camera_window_fraction_of_incident']<=r['scalar_output_norm_fraction']+1e-5<=1.011
    zero=np.load(D/'camera_tilt_0.npz');shifts=[]
    for angle in [1.,9.4]:
        image=np.load(D/f'camera_tilt_{angle:g}.npz');expected=470*np.sin(np.deg2rad(angle))
        for ch in ['LCP','RCP','LP']:
            r=registration(zero[ch],image[ch],expected);r.update(channel=ch,synthetic_tilt_deg=angle);shifts.append(r)
            if angle==1:assert abs(r['x_um']-expected)<1.67 and abs(r['y_um'])<1.67,r
    for p in [ROOT/'before_after.png',A/'energy_budget.png',A/'centre_edge_corner_psfs.png']:
        with Image.open(p) as image:image.verify()
    evidence=dict(status='PASS_IMPROVED_OPTICAL_MODEL_ITERATION',cpu_cores=4,accepted_new_shapes=[[r['width_nm'],r['length_nm']] for r in lib['accepted_additions']],
                  baseline_preserved=True,same_energy_definition=True,both_channels_improve=True,registration_flags=0,synthetic_shift_checks=shifts,
                  final_screening_complete=True,selected_coefficients_and_mapping_match_simulation=True,
                  material_indices_measured=False,whole_chip_Maxwell=False,fabrication_qualified=False,
                  limits='Coarse-grid temporal stability and one geometry-preserving fine-grid run per new entry. Fine-grid temporal doubling and all-chip coupling remain unverified.')
    (ROOT/'FINAL_VERIFICATION.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2))

if __name__=='__main__':main()
