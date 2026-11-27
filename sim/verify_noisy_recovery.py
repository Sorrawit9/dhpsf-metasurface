"""Verify all noisy/LP readouts and reconstruct reported statistics."""
import json,hashlib
import numpy as np
from noisy_wavefront_recovery import OUT,SOURCE,CLEAN,summarize,add_camera_noise
from wavefront_decoder import recover_phase

def main():
    result=json.loads((OUT/'results.json').read_text());assert result['status']=='COMPLETE'
    assert len(result['runs'])==30
    cpu=json.loads((OUT/'cpu_runtime.json').read_text());assert len(cpu['allowed_cpu_ids'])==4
    for row in result['runs']:
        data=np.load(OUT/row['array_file']);axis=data['axis_um'];X,Y=np.meshgrid(axis,axis)
        k=2*np.pi/.532
        true=(k*(X*X+Y*Y)/(2*100000) if row['case']=='defocus' else k*(np.sin(np.deg2rad(.5))*X+np.sin(np.deg2rad(-.25))*Y))
        true-=true.mean();assert np.allclose(true,data['input_phase_rad'])
        readout=json.loads((OUT/row['readout_file']).read_text())
        n=len(axis);assert n*n==len(readout)==row['apertures']
        shift=np.array([r['shift_um'] for r in readout]).reshape(n,n,2)/470.
        gradient=k*shift/np.sqrt(1+(shift**2).sum(axis=-1,keepdims=True))
        assert np.allclose(gradient[:,:,0],data['gx']) and np.allclose(gradient[:,:,1],data['gy'])
        phase=recover_phase(gradient[:,:,0],gradient[:,:,1],80.)
        assert np.allclose(phase,data['recovered_phase_rad'],atol=1e-9)
        error=phase-true;assert np.allclose(error,data['error_rad']) and np.isfinite(error).all()
        rms=float(np.sqrt(np.mean(error**2)))
        assert np.isclose(rms,row['phase_rmse_rad']) and np.isclose(rms*532/(2*np.pi),row['opd_rmse_nm'])
        assert row['failed_fits']==sum(not r['converged'] or r['at_bound'] for r in readout)
        assert np.isclose(row['noise']['sigma_gray'],row['noise_fraction']*200)
    recalculated=summarize(result['runs']);assert recalculated==result['summary']
    for group in recalculated:assert group['repeats']==(1 if group['noise_fraction']==0 else 3)
    flat=np.load(SOURCE/'camera_tilt_0.npz');lp=np.load(OUT/'LP_camera_flat.npz')['LP']
    assert np.array_equal(lp,flat['LP'])
    difference=float(np.linalg.norm(lp-.5*(flat['LCP']+flat['RCP']))/np.linalg.norm(lp))
    assert difference>1e-4,'LP must retain coherent interference instead of circular intensity averaging'
    # At each LP noise setting both channels must use the SAME random camera frame.
    for frac in [0.,.01,.05]:
        for seed in ([123] if frac==0 else [123,456,789]):
            pair=[r for r in result['runs'] if r['case']=='defocus' and r['input']=='LP' and r['noise_fraction']==frac and r['seed']==seed]
            assert len(pair)==2 and pair[0]['gain']==pair[1]['gain'] and pair[0]['noise']==pair[1]['noise']
    paths=[SOURCE/'effective_chip_pupil.npz',SOURCE/'camera_tilt_0.npz',CLEAN/'camera_defocus.npz',OUT/'LP_camera_defocus.npz',OUT/'LP_camera_tilt_xy.npz']
    previous=json.loads((CLEAN/'VERIFICATION.json').read_text())['source_sha256']
    for p in paths[:2]:assert hashlib.sha256(p.read_bytes()).hexdigest()==previous[p.name],'Source optical model changed'
    verification=dict(status='PASS_RECALCULATED_NOISE_AND_LP_RESULTS',runs_verified=30,
        relative_LP_flat_difference_from_incoherent_average=difference,
        failed_fits_total=sum(r['failed_fits'] for r in result['runs']),
        high_residual_fits_total=sum(r['high_residual_fits'] for r in result['runs']),
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        scope='Metric and readout consistency; noise model demonstration, not camera calibration or blind spot classification validation.')
    (OUT/'VERIFICATION.json').write_text(json.dumps(verification,indent=2))
    print(json.dumps(verification,indent=2))
if __name__=='__main__':main()
