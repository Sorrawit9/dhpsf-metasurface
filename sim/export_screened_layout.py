"""Export the previous draft plus only recent edge changes supported in 2x2."""
from pathlib import Path
import csv,json
import numpy as np
BASE=Path(__file__).parent;OUT=BASE/'repaired_layout_2x2_screened'
def main():
    result=json.loads((BASE/'patch_validation_2x2/results.json').read_text())
    assert not result['unresolved'], 'Unresolved physical runs: do not finalize screened layout.'
    previous=np.load(BASE/'repaired_layout_round2/geometry.npz');candidate=np.load(BASE/'repaired_layout_round3/geometry.npz')
    assert np.array_equal(previous['aperture'],candidate['aperture'])
    lib=json.loads((BASE/'mapped_dhpsf/results.json').read_text())['library']
    latest=json.loads((BASE/'repaired_layout_round3/results.json').read_text())['changes']
    accepted={s['site'] for s in result['sites'] if s['supported_in_2x2']}
    mask=previous['aperture'];ids=np.full(mask.shape,-1);ids[mask]=previous['library_id']
    theta=np.zeros(mask.shape);theta[mask]=previous['rotation_rad']
    newids=ids.copy();newids[mask]=candidate['library_id'];newtheta=theta.copy();newtheta[mask]=candidate['rotation_rad']
    changes=[]
    for change in latest:
        if change['site'] not in accepted:continue
        i=int(np.argmin(abs(previous['x_m']-change['x_um']*1e-6)));j=int(np.argmin(abs(previous['y_m']-change['y_um']*1e-6)))
        assert ids[j,i]!=newids[j,i]
        ids[j,i]=newids[j,i];theta[j,i]=newtheta[j,i];changes.append(change)
    selected=ids[mask];rotation=theta[mask]
    c=np.array([complex(r['c_real'],r['c_imag']) for r in lib]);a=np.array([complex(r['a_real'],r['a_imag']) for r in lib])
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'geometry.npz',x_m=previous['x_m'],y_m=previous['y_m'],aperture=mask,library_id=selected,rotation_rad=rotation,cross_coefficient=c[selected],co_coefficient=a[selected])
    x,y=np.meshgrid(previous['x_m'],previous['y_m']);degrees=np.remainder(np.rad2deg(rotation),180.);degrees[degrees>=180]=0.
    with (OUT/'pillar_layout.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['x_um','y_um','width_nm','length_nm','rotation_deg','library_id'])
        for xx,yy,k,t in zip(x[mask]*1e6,y[mask]*1e6,selected,degrees):writer.writerow([xx,yy,lib[k]['width_nm'],lib[k]['length_nm'],t,k])
    meta=dict(pillar_count=int(mask.sum()),accepted_2x2_sites=sorted(accepted),new_changes=changes,
              rejected_recent_sites=[s['site'] for s in result['sites'] if not s['supported_in_2x2']],
              previous_three_changes_preserved=True,
              status='Sparse periodic 2x2 screening for recent three edge repairs. Previous center/middle repairs still have pair-only evidence. Not full-lens validation.')
    (OUT/'results.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
