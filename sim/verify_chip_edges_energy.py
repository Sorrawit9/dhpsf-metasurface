"""Verify completed edge/energy artifacts without rerunning optical simulations."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
from test_chip_energy_metrics import check
from test_template_registration import check as template_check

B=Path(__file__).parent;O=B/'chip_edge_energy_audit'

def main():
    check();controls=[template_check(tolerance=t) for t in [1e-9,1e-7]]
    r=json.loads((O/'results.json').read_text());rows=[]
    for ch,count in [('LCP',324),('RCP',289)]:
        rr=json.loads((O/f'{ch}_apertures.json').read_text());assert len(rr)==count
        assert len({tuple(a['centre_um']) for a in rr})==count
        rows+=rr
    assert len(rows)==613 and r['complete_apertures_measured']==613
    assert r['source_camera_sha256']==hashlib.sha256((B/'full_chip_sim_v2/camera_tilt_0.npz').read_bytes()).hexdigest()
    assert r['geometry_changed'] is False and r['cpu_cores']==4
    cpu=json.loads((O/'cpu_runtime.json').read_text());assert cpu['allowed_cpu_ids']==[0,1,2,3]
    retries=[a['registration'] for a in rows if 'retry_rotation_change_deg' in a['registration']]
    assert all(a['retry_rotation_change_deg']<.02 for a in retries)
    flags=sum(not a['registration']['converged'] or a['registration']['fit_at_rigid_bound'] for a in rows)
    assert flags==r['registration_flags']
    for b in r['energy_budgets']:
        useful=[]
        for v in b['radii']:
            p=v['partition_of_incident'];assert np.isclose(sum(p.values()),1,atol=1e-10)
            assert min(p.values())>=0
            assert p['useful_cross']<=b['camera_window_cross_fraction']<=b['full_plane_cross_fraction']+1e-6
            assert b['camera_window_co_fraction']<=b['full_plane_co_fraction']+1e-6
            selected=[a for a in rows if a['channel']==b['channel']]
            incident=json.loads((O/'cache_manifest.json').read_text())['incident_scalar_area_um2']
            direct=sum(a['energy'][str(v['radius_um'])]['cross'] for a in selected)/incident
            assert np.isclose(direct,p['useful_cross'],atol=1e-12)
            useful.append(p['useful_cross'])
        assert np.all(np.diff(useful)>=0)
    for name in ['centre_edge_corner_psfs.png','energy_budget.png','chip_spatial_metrics.png']:
        with Image.open(O/name) as image:image.verify()
    comparisons=[]
    for ch in ['LCP','RCP']:
        d={a['region']:a for a in r['region_summaries'] if a['channel']==ch}
        comparisons.append(dict(channel=ch,centre_count=d['centre']['count'],perimeter_count=d['perimeter']['count'],
                                perimeter_minus_centre_useful_local_percentage_points=100*(d['perimeter']['median_useful_cross_per_nominal_cell']-d['centre']['median_useful_cross_per_nominal_cell'])))
    evidence=dict(status='PASS_EDGE_AND_ENERGY_ACCOUNTING' if flags==0 else 'PASS_ENERGY_WITH_REGISTRATION_FLAGS',
                  complete_apertures=613,registration_flags=flags,stable_relaxed_optimizer_retries=len(retries),
                  independent_template_controls=controls,ROI_and_FFT_controls='PASS',energy_partition_and_monotonic_ROI_checks='PASS',
                  original_camera_hash_unchanged=True,comparison=comparisons,
                  steps_3_4_run=False,scope='Defined camera-resolution scalar energy estimate; no grid convergence or physical Maxwell efficiency claim.')
    (O/'verification.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps(evidence,indent=2))

if __name__=='__main__':main()
