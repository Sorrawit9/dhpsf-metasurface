"""Re-extract optical observables from saved intermediate-grid raw phasors."""
from pathlib import Path
import json
import numpy as np

B=Path(__file__).parent
OUT=B/'intermediate_833_20261015'

def flux(p):
    p=np.asarray(p)[0,0]
    return float(np.mean(.5*np.real(p[0]*p[3].conj()-p[1]*p[2].conj())))

def main():
    ref=np.load(OUT/'reference.npz');checks=[]
    for path in sorted(OUT.glob('time*.json')):
        row=json.loads(path.read_text());raw=np.load(path.with_suffix('.npz'))
        t=flux(raw['transmitted'])/float(ref['incident_flux'])
        r=-flux(raw['upstream']-ref['upstream'])/float(ref['incident_flux'])
        x,y=raw['transmitted'][0,0,:2].mean(axis=(1,2,3))/ref['bare_e']
        q=abs(x-y)**2/(abs(x-y)**2+abs(x+y)**2)
        actual=dict(transmission=t,reflection=r,energy_balance=t+r,cross_power=t*float(q),
            co_power=t*(1-float(q)),converted_phase_deg=float(np.angle(x-y,deg=True)),
            retardance_deg=float(np.angle(x/y,deg=True)))
        errors={k:float(abs(v-row[k])) for k,v in actual.items()}
        assert max(errors[k] for k in ['transmission','reflection','cross_power','co_power','energy_balance'])<1e-6,errors
        assert errors['converted_phase_deg']<1e-4 and errors['retardance_deg']<1e-4,errors
        assert np.isclose(row['grid_nm']*12,100) and np.isclose(row['grid_nm']*27,225)
        checks.append(dict(file=path.name,absolute_errors=errors))
    assert len(checks)==3,'Expected all 0.4, 0.8 and 1.6 ps milestones'
    material_match=False
    with np.load(OUT/'checkpoint.npz') as checkpoint:
        for name in checkpoint.files:
            if not name.startswith('a'):continue
            array=checkpoint[name]
            if array.shape!=(1,42,42,420):continue
            mask=np.isclose(array[0],1/2.2**2,atol=1e-7,rtol=0)
            if not mask.any():continue
            expected=np.zeros_like(mask);expected[15:27,7:34,132:252]=True
            np.testing.assert_array_equal(mask,expected)
            assert int(mask.sum())==12*27*120
            material_match=True
            break
    assert material_match,'Saved state must contain the expected n=2.2 post map'
    result=dict(status='PASS_RAW_PHASOR_REEXTRACTION',checks=checks,
        geometry_cells=dict(width=12,length=27,height=120,pitch=42),
        saved_material_map_verified=True,post_voxels=12*27*120)
    (OUT/'VERIFICATION.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
