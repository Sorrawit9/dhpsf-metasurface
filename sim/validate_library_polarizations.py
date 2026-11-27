"""Independent linear-source check of circular-input Jones recovery."""
from pathlib import Path
import json
import numpy as np
from loguru import logger
from run_unitcell import build,flux
from material_index_sweep import replace_pillar_index
from library_trial_metrics import extract

B=Path(__file__).parent;OUT=B/'library_n22_trial_20261015'

def main():
    logger.remove();OUT.mkdir(exist_ok=True)
    if (OUT/'polarization_validation.json').exists():
        assert json.loads((OUT/'polarization_validation.json').read_text())['passed'];return
    circle=np.load(B/'material_index_20261015/long800/n2.2_100x225.npz')
    ref=np.load(B/'material_index_20261015/long800/reference.npz')
    expected=extract(circle['upstream'],circle['transmitted'],ref['upstream'],ref['bare_e'])
    solve,eps,_,_=build(12.5,80,'x')
    uniform=tuple(np.asarray(v) for v in solve(eps('homogeneous')))
    bare=tuple(np.asarray(v) for v in solve(eps('bare')))
    sinc=flux(uniform[0]);bare_e=complex(bare[1][0,0,0].mean())
    np.savez_compressed(OUT/'linear_reference.npz',upstream=uniform[0],bare_e=bare_e,incident_flux=sinc,bare_transmitted=bare[1])
    solve,eps,_,_=build(12.5,800,'x')
    results=[]
    for axis,w,l in [('x',100,225),('y',225,100)]:
        path=OUT/f'linear_check_{axis}.npz'
        if path.exists():
            saved=np.load(path);up,tr=saved['upstream'],saved['transmitted']
        else:
            up,tr,xz,tail=tuple(np.asarray(v) for v in solve(replace_pillar_index(eps('pillar',w,l),2.2)))
            np.savez_compressed(path,upstream=up,transmitted=tr,xz=xz,tail=tail)
        power=flux(tr)/sinc;phase=float(np.angle(complex(tr[0,0,0].mean())/bare_e,deg=True))
        errors=dict(power=abs(power-expected[f'power_{axis}']),phase_deg=abs((phase-expected[f'phase_{axis}_deg']+180)%360-180))
        cross_mean_ratio=float(abs(tr[0,0,1].mean())/abs(tr[0,0,0].mean()))
        passed=errors['power']<1e-4 and errors['phase_deg']<.02 and cross_mean_ratio<1e-4
        results.append(dict(axis=axis,simulated_shape_nm=[w,l],power=power,phase_deg=phase,
            errors=errors,cross_mean_ratio=cross_mean_ratio,passed=passed))
        print('LINEAR_CHECK '+json.dumps(results[-1]),flush=True)
    result=dict(passed=all(r['passed'] for r in results),checks=results,
        method='y uses x-source on transposed rectangle in square isotropic periodic cell; compares same 800 fs duration.',
        scope='One geometry; other unrotated rectangles rely on the same mirror-symmetry assumption.')
    (OUT/'polarization_validation.json').write_text(json.dumps(result,indent=2))
    assert result['passed'],result
    print('POLARIZATION_RECOVERY_VALIDATED',flush=True)

if __name__=='__main__':main()
