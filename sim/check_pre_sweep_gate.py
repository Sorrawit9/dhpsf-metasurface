"""Physics validation gate. Diagnostic runs only; never resumes the library batch."""
from pathlib import Path
import json
import numpy as np
from loguru import logger
from run_unitcell import build
from material_index_sweep import replace_pillar_index
from full_jones_metrics import extract_full

B=Path(__file__).parent;OUT=B/'library_n22_fulljones_20261016';TEST=OUT/'pre_sweep_tests'

def main():
    logger.remove();TEST.mkdir(exist_ok=True)
    criteria=dict(reference_energy_error_max=.001,superposition_error_max=.001,
        square_relative_cross_amplitude_max=1e-4,square_relative_diagonal_difference_max=.001)
    (TEST/'CRITERIA.json').write_text(json.dumps(criteria,indent=2))
    refs=[dict(np.load(OUT/f'reference_{p}.npz')) for p in ['x','y']]
    runs=[]
    for pol in ['x','y']:
        file=TEST/f'square200_{pol}_400.npz'
        if not file.exists():
            solve,eps,_,_=build(12.5,400,pol)
            up,tr,xz,tail=tuple(np.asarray(v) for v in solve(replace_pillar_index(eps('pillar',200,200),2.2)))
            np.savez_compressed(file,upstream=up,transmitted=tr,xz=xz,tail=tail)
        runs.append(dict(np.load(file)))
        print('SQUARE_TEST_SAVED '+pol,flush=True)
    square=extract_full(runs,refs);J=np.array(square['jones_real'])+1j*np.array(square['jones_imag'])
    relative_cross=float(max(abs(J[0,1])/abs(J[1,1]),abs(J[1,0])/abs(J[0,0])))
    diagonal=float(abs(J[0,0]-J[1,1])/max(abs(J[0,0]),abs(J[1,1])))
    symmetry=dict(relative_cross_amplitude=relative_cross,relative_diagonal_difference=diagonal,
        passed=relative_cross<1e-4 and diagonal<.001,
        note='Short 400 fs symmetry diagnostic, not a temporal-convergence certification.')
    reference_errors=[abs(float(ref['bare_T'])+float(ref['bare_R'])-1) for ref in refs]
    superposition=json.loads((OUT/'superposition_validation.json').read_text())
    entries=json.loads((OUT/'entries_progress.json').read_text())
    time_pass=next(e for e in entries if (e['width_nm'],e['length_nm'])==(100,225))['temporal_check']['passed']
    gate=dict(reference_energy_pass=max(reference_errors)<.001,reference_energy_errors=reference_errors,
        linear_superposition_pass=superposition['passed'],square_symmetry=symmetry,
        representative_temporal_and_axis_energy_pass=time_pass,
        full_jones_second_mesh_checked=False,
        ready_for_library_sweep=False,
        status='HOLD_FOR_PHYSICS_VALIDATION',completed_library_cases=len(entries),
        missing=['Explain and bound cross-polarized response in aligned symmetric geometry.',
            'Pass representative per-input temporal and energy checks.',
            'Validate full Jones response on a second grid.'])
    (TEST/'square_metrics.json').write_text(json.dumps(square,indent=2))
    (OUT/'PRE_SWEEP_GATE.json').write_text(json.dumps(gate,indent=2))
    (OUT/'STATUS.json').write_text(json.dumps(dict(status='STOPPED_FOR_VALIDATION',completed_cases=len(entries),total_cases=9),indent=2))
    print('PRE_SWEEP_GATE '+json.dumps(gate),flush=True)

if __name__=='__main__':main()
