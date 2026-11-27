"""Build a complex Jones library from paired, unrotated linear-source runs.

Coefficients are normalized to incident power, with the bare interface as phase
reference. Geometry swaps add pi to cross phase, so useful coverage is modulo pi.
"""
from pathlib import Path
import json
import numpy as np

BASE = Path(__file__).parent

def load_library():
    candidates = []
    for folder in [BASE, BASE/'candidate', BASE/'search_round2', BASE/'phase_expansion']:
        path = folder/'results_dx12.5.json'
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        manifest_path=folder/'config.json'
        manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        bare = next(r for r in rows if r['kind'] == 'bare')
        shapes = {(r['width_x_nm'], r['width_y_nm']):r for r in rows if r['kind']=='pillar'}
        extension_path=folder/'validated_pairs.json'
        if extension_path.exists():
            for r in json.loads(extension_path.read_text()):
                shapes[r['width_x_nm'],r['width_y_nm']]=r
        for (w,h), rx in shapes.items():
            if w >= h or (h,w) not in shapes:
                continue
            ry = shapes[h,w]
            t = lambda r: np.sqrt(bare['transmission'])*r['amplitude_relative_bare']*np.exp(1j*np.deg2rad(r['phase_relative_bare_deg']))
            tx,ty = t(rx),t(ry)
            c,a = (tx-ty)/2,(tx+ty)/2
            error = max(abs(rx['energy_balance']-1),abs(ry['energy_balance']-1))
            candidates.append(dict(width_nm=w,length_nm=h,grid_nm=rx['grid_nm'],duration_fs_x=rx.get('duration_fs',manifest.get('duration_fs')),
                                   duration_fs_y=ry.get('duration_fs',manifest.get('duration_fs')),c_real=float(c.real),c_imag=float(c.imag),
                                   a_real=float(a.real),a_imag=float(a.imag),cross_power=float(abs(c)**2),
                                   co_power=float(abs(a)**2),phase_mod_pi_deg=float(np.rad2deg(np.angle(c)%np.pi)),
                                   energy_error=error,accepted=bool(error<.005),source=str(path),
                                   extension_source=str(extension_path) if extension_path.exists() else None))
    # Recover Jones eigenvalues from the two known circular-input components.
    # This fixes the circular-basis gauge; a projection basis with an arbitrary
    # incident global phase would not give a consistent propagation phase.
    folder=BASE/'fine_circular'
    check=BASE/'fine_duration_validation.json'
    if check.exists():
        validation=json.loads(check.read_text())
        bare=np.load(folder/'bare_0_0_dx10.npz')['transmitted'][0,0,:2].mean(axis=(1,2,3))
        ratio=bare[1]/bare[0]
        assert abs(abs(ratio)-1)<.02 and abs(ratio.real)<.02
        def coefficient(path):
            out=np.load(path)['transmitted'][0,0,:2].mean(axis=(1,2,3))
            tx,ty=out/bare
            return (tx-ty)/2,(tx+ty)/2
        c,a=coefficient(BASE/'fine_duration_validation.npz')
        short,_=coefficient(folder/'pillar_110.0_260.0_dx10.npz')
        phase_drift=float(np.rad2deg(np.angle(c/short)))
        c=c/abs(c)*np.sqrt(validation['long_cross_power'])
        a=a/abs(a)*np.sqrt(validation['transmission']-validation['long_cross_power'])
        candidates.append(dict(width_nm=110.,length_nm=260.,grid_nm=10.,duration_fs=1400.,c_real=float(c.real),c_imag=float(c.imag),
                               a_real=float(a.real),a_imag=float(a.imag),cross_power=float(abs(c)**2),co_power=float(abs(a)**2),
                               phase_mod_pi_deg=float(np.rad2deg(np.angle(c)%np.pi)),
                               energy_error=abs(validation['energy_balance']-1),
                               phase_drift_500_to_1400fs_deg=phase_drift,
                               accepted=bool(validation['passes_energy'] and validation['passes_duration']),
                               source=str(BASE/'fine_duration_validation.npz')))
    return candidates

def coverage(rows, threshold):
    phases=np.sort([r['phase_mod_pi_deg'] for r in rows if r['accepted'] and r['cross_power']>=threshold])
    return dict(min_cross_power=threshold,count=len(phases),
                largest_gap_deg=float(np.diff(np.r_[phases,phases[0]+180]).max()) if len(phases) else 180.)

if __name__ == '__main__':
    rows=load_library()
    result=dict(candidates=rows,coverage=[coverage(rows,t) for t in [.3,.5,.7]],
                note='Energy closure checked; finite-duration phase convergence and neighboring-pillar coupling not established.')
    (BASE/'phase_library.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
