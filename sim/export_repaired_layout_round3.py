"""Export only local changes supported by both-input Maxwell comparisons."""
from pathlib import Path
import json,csv
import numpy as np

BASE=Path(__file__).parent;OUT=BASE/'repaired_layout_round3';OUT.mkdir(exist_ok=True)
def main():
    g=np.load(BASE/'repaired_layout_round2/geometry.npz')
    repair=json.loads((BASE/'local_repairs_round3/fdtd/results.json').read_text())
    lib=json.loads((BASE/'mapped_dhpsf/results.json').read_text())['library']
    mask=g['aperture'];ids=np.full(mask.shape,-1);ids[mask]=g['library_id']
    angle=np.zeros(mask.shape);angle[mask]=g['rotation_rad'];changes=[]
    for site in repair['sites']:
        if not site['improves_both_input_average'] or site['selected_proposal']=='baseline':continue
        row=next(r for r in repair['cases'] if r['site']==site['site'] and r['proposal']==site['selected_proposal'] and r.get('input_hand',1)==1)
        turn=np.pi/2 if row['original_pair_axis']=='y' else 0.
        for (j,i),p in zip(row['cells_yx'],row['pillars']):
            k=next(k for k,r in enumerate(lib) if (r['width_nm'],r['length_nm'])==(p['width_nm'],p['length_nm']))
            t=p['theta_rad']+turn
            if ids[j,i]!=k or abs(np.angle(np.exp(2j*(t-angle[j,i]))))>1e-10:
                changes.append(dict(site=site['site'],x_um=float(g['x_m'][i]*1e6),y_um=float(g['y_m'][j]*1e6),
                                    old_width_nm=lib[ids[j,i]]['width_nm'],old_length_nm=lib[ids[j,i]]['length_nm'],
                                    new_width_nm=p['width_nm'],new_length_nm=p['length_nm']))
            ids[j,i]=k;angle[j,i]=t
    c=np.array([complex(r['c_real'],r['c_imag']) for r in lib]);a=np.array([complex(r['a_real'],r['a_imag']) for r in lib])
    selected=ids[mask];rotation=angle[mask]
    np.savez_compressed(OUT/'geometry.npz',x_m=g['x_m'],y_m=g['y_m'],aperture=mask,library_id=selected,rotation_rad=rotation,
                        cross_coefficient=c[selected],co_coefficient=a[selected])
    X,Y=np.meshgrid(g['x_m'],g['y_m']);deg=np.remainder(np.rad2deg(rotation),180.);deg[deg>=180]=0.
    with (OUT/'pillar_layout.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['x_um','y_um','width_nm','length_nm','rotation_deg','library_id'])
        for x,y,k,t in zip(X[mask]*1e6,Y[mask]*1e6,selected,deg):writer.writerow([x,y,lib[k]['width_nm'],lib[k]['length_nm'],t,k])
    result=dict(pillar_count=int(mask.sum()),changed_pillars=len(changes),changes=changes,local_tests=repair['sites'],
                status='Draft with sparse local Maxwell-supported changes; other sites and full 2D neighborhoods remain uncorrected.')
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()


