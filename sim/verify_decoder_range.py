"""Independent metric/threshold verification of the discrete wide-angle sweep."""
import json,hashlib
import numpy as np
from sim_decoder_range import OUT,SOURCE,PROBES,CRITERIA,probe_id

def main():
    result=json.loads((OUT/'results.json').read_text());manifest=json.loads((OUT/'MANIFEST.json').read_text())
    assert result['criteria']==manifest['criteria']==CRITERIA
    assert len(result['results'])==len(PROBES)==17
    cpu=json.loads((OUT/'cpu_runtime.json').read_text());assert len(cpu['allowed_cpu_ids'])==4
    recomputed=[];worst=0.;minsuccess=1.;worst_alias=0.
    for angle,az in PROBES:
        row=next(r for r in result['results'] if r['input_signed_angle_deg']==angle and r['azimuth_deg']==az)
        decoded=json.loads((OUT/(probe_id(angle,az)+'_readout.json')).read_text())
        raw=np.load(OUT/(probe_id(angle,az)+'_camera.npz'));assert raw['LP'].shape==(1024,1024)
        assert np.isfinite(raw['LP']).all() and raw['LP'].min()>=0
        reg=decoded['global_registration'];assert reg==row['global_registration']
        truth=np.array([np.sin(np.deg2rad(angle))*np.cos(np.deg2rad(az)),
                        np.sin(np.deg2rad(angle))*np.sin(np.deg2rad(az)),np.cos(np.deg2rad(angle))])
        passed=not reg['at_bound'] and reg['competing_peak_ratio']<=.95
        for ch in ['LCP','RCP']:
            records=[r for r in decoded['apertures'] if r['channel']==ch]
            assert len(records)==(324 if ch=='LCP' else 289)
            total=np.array([r['shift_um'] for r in records]);residual=np.array([r['residual_shift_um'] for r in records])
            assert np.allclose(total,residual+np.array(reg['shift_um']))
            slope=total/470.;unit=np.column_stack([slope,np.ones(len(slope))]);unit/=np.linalg.norm(unit,axis=1,keepdims=True)
            errors=np.rad2deg(np.arccos(np.clip(unit@truth,-1,1)))
            assert np.allclose(errors,[r['angular_error_deg'] for r in records],atol=1e-7)
            ok=np.array([r['converged'] and not r['at_bound'] for r in records])&(errors<=.2)
            measured=next(c for c in row['channels'] if c['channel']==ch)
            assert np.isclose(measured['success_fraction'],ok.mean())
            assert np.isclose(measured['max_angular_error_deg'],errors.max(),atol=1e-7)
            assert np.isclose(measured['p95_angular_error_deg'],np.percentile(errors,95),atol=1e-7)
            passed=passed and ok.mean()>=.99
            worst=max(worst,float(errors.max()));minsuccess=min(minsuccess,float(ok.mean()))
        assert bool(passed)==row['passed'];worst_alias=max(worst_alias,reg['competing_peak_ratio'])
        recomputed.append(bool(passed))
    allpass=all(recomputed)
    assert (result['status']=='PASS_ALL_DECLARED_PROBES')==allpass
    prior=json.loads((OUT.parent/'wavefront_recovery_20261015/VERIFICATION.json').read_text())['source_sha256']
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE/'effective_chip_pupil.npz',SOURCE/'camera_tilt_0.npz']}
    assert hashes==prior,'Source changed from verified pupil/calibration'
    verification=dict(status='PASS_RECALCULATED_METRICS',all_declared_probes_passed=allpass,
        probes_checked=len(recomputed),aperture_readouts_checked=len(recomputed)*613,
        worst_aperture_angular_error_deg=worst,minimum_channel_success_fraction=minsuccess,
        maximum_competing_global_peak_ratio=worst_alias,source_sha256=hashes,
        scope='Noiseless common-tilt effective-pupil decoder test at discrete probes; physical angle response and blind independent spot classification not validated.')
    (OUT/'VERIFICATION.json').write_text(json.dumps(verification,indent=2))
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
