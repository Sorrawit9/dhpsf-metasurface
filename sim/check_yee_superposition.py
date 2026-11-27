"""Independent circular-source test after the material-layout correction."""
from pathlib import Path
import json
import numpy as np
from loguru import logger
from run_unitcell import build
from material_index_sweep import replace_pillar_index
from yee_material import staggered_inverse_permittivity

B=Path(__file__).parent;OUT=B/'yee_validation_20261016/dx125'

def main():
    logger.remove();folder=OUT/'100x225';path=folder/'circular_800.npz'
    if not path.exists():
        solve,eps,_,_=build(12.5,800,'circular')
        up,tr,xz,tail=tuple(np.asarray(v) for v in solve(staggered_inverse_permittivity(replace_pillar_index(eps('pillar',100,225),2.2))))
        np.savez_compressed(path,upstream=up,transmitted=tr,xz=xz,tail=tail)
    measured=np.load(path)['transmitted'][0,0,:2].mean(axis=(1,2,3))
    # Homogeneous silica is unchanged by the material-layout operation.
    uc=np.load(B/'material_index_20261015/long800/reference.npz')['upstream'][0,0,:2].mean(axis=(1,2,3))
    predicted=np.zeros(2,complex)
    for k,pol in enumerate(['x','y']):
        reference=np.load(OUT/f'reference_{pol}.npz')
        linear=np.load(folder/f'{pol}_800.npz')['transmitted'][0,0,:2].mean(axis=(1,2,3))
        predicted+=linear*uc[k]/reference['upstream'][0,0,k].mean()
    error=float(np.linalg.norm(predicted-measured)/np.linalg.norm(measured))
    result=dict(relative_mean_field_error=error,threshold=.001,passed=error<.001,
        duration_fs=800,material_layout='Electric-component Yee aligned',
        note='Linear x/y runs predict an independent circular-input run; unchanged homogeneous silica incident reference.')
    (OUT/'superposition_validation.json').write_text(json.dumps(result,indent=2))
    assert result['passed'],result
    print('YEE_SUPERPOSITION '+json.dumps(result),flush=True)

if __name__=='__main__':main()
