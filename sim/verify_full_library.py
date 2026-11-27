"""Independently check raw fields, matrix powers, phases, and acceptance labels."""
from pathlib import Path
import json
import numpy as np

B=Path(__file__).parent;OUT=B/'library_n22_fulljones_20261016'

def flux(p):
    p=np.asarray(p)[0,0]
    return float(np.real(p[0]*p[3].conj()-p[1]*p[2].conj()).mean()/2)

def main():
    dataset=json.loads((OUT/'library_all.json').read_text());assert len(dataset['entries'])==9
    refs=[dict(np.load(OUT/f'reference_{p}.npz')) for p in ['x','y']]
    checks=[]
    for entry in dataset['entries']:
        folder=OUT/f'{entry["width_nm"]}x{entry["length_nm"]}'
        for duration in [400,800,1600]:
            row=json.loads((folder/f'time{duration}.json').read_text())
            J=np.array(row['jones_real'])+1j*np.array(row['jones_imag'])
            max_error=0.
            for k,pol in enumerate(['x','y']):
                raw=np.load(folder/f'{pol}_{duration}.npz');ref=refs[k]
                T=flux(raw['transmitted'])/float(ref['incident_flux'])
                R=-flux(raw['upstream']-ref['upstream'])/float(ref['incident_flux'])
                assert abs(T-row[f'transmission_{pol}'])<1e-7
                assert abs(R-row[f'reflection_{pol}'])<1e-7
                assert abs(np.sum(abs(J[:,k])**2)-T)<1e-7
                measured=raw['transmitted'][0,0,:2].mean(axis=(1,2,3))/complex(ref['bare_e'])
                for i in range(2):
                    if abs(J[i,k])>1e-7:
                        phase_error=abs(np.angle(J[i,k]/measured[i],deg=True));assert phase_error<1e-4
                        max_error=max(max_error,float(phase_error))
            U=np.array([[1,1],[1j,-1j]])/np.sqrt(2);C=U.conj().T@J@U
            assert abs(abs(C[1,0])**2-row['cross_plus_to_minus'])<1e-7
            assert abs(abs(C[0,1])**2-row['cross_minus_to_plus'])<1e-7
            checks.append(dict(shape_nm=[entry['width_nm'],entry['length_nm']],duration_fs=duration,max_phase_error_deg=max_error))
        a=json.loads((folder/'time800.json').read_text());b=json.loads((folder/'time1600.json').read_text())
        power=max(abs(a[k]-b[k]) for k in ['transmission_x','transmission_y','cross_plus_to_minus','cross_minus_to_plus'])
        phase=max(abs((a[k]-b[k]+180)%360-180) for k in ['phase_x_deg','phase_y_deg'])
        energy=max(a['max_axis_energy_error'],b['max_axis_energy_error'])<.005
        accepted=bool(power<.005 and phase<2 and energy and not b['raw_power_overshoot'])
        assert accepted==entry['accepted_for_trial']
    assert json.loads((OUT/'superposition_validation.json').read_text())['passed']
    assert sum(e['accepted_for_trial'] for e in dataset['entries'])==dataset['accepted_count']
    result=dict(status='PASS_INDEPENDENT_RAW_FIELD_AND_LABEL_CHECKS',raw_snapshots_checked=len(checks),
        input_runs_checked=2*len(checks),checks=checks)
    (OUT/'VERIFICATION.json').write_text(json.dumps(result,indent=2))
    print('VERIFIED '+json.dumps(dict(snapshots=len(checks),input_runs=2*len(checks))),flush=True)

if __name__=='__main__':main()
