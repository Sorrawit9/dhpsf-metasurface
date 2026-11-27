"""Prepare local geometry hypotheses for direct Maxwell comparison."""
from pathlib import Path
import json
import numpy as np
from map_dual_mask import choose

BASE=Path(__file__).parent;OUT=BASE/'local_repairs';OUT.mkdir(exist_ok=True)
def main():
    cases=json.loads((BASE/'neighbor_audit/selected_cases.json').read_text())
    g=np.load(BASE/'mapped_dhpsf/mapped_geometry.npz');mask=g['aperture']
    lib=json.loads((BASE/'mapped_dhpsf/results.json').read_text())['library']
    ts=[np.load(BASE/'ideal_dhpsf'/f'{ch}_target_phase.npz') for ch in ['LCP','RCP']]
    maps={}
    for n in ['original','smooth_003','smooth_010','smooth_030']:
        v=np.load(BASE/'layout_candidates'/n/'geometry.npz');ids=np.full(mask.shape,-1);ids[mask]=v['library_id'];maps[n]=ids
    descriptions=[]
    for case in cases:
        cells=[]
        for off in [-.175,.175]:
            x=(case['x_um']+off*(case['original_pair_axis']=='x'))*1e-6
            y=(case['y_um']+off*(case['original_pair_axis']=='y'))*1e-6
            cells.append((int(np.argmin(abs(g['y_m']-y))),int(np.argmin(abs(g['x_m']-x)))))
        descriptions.append(dict(name=case['name'],ids_by_variant={n:[int(z[j,i]) for j,i in cells] for n,z in maps.items()}))
    (OUT/'global_candidate_pair_changes.json').write_text(json.dumps(descriptions,indent=2),encoding='utf-8')
    # One experimentally problematic site; do not blindly alter the full lens.
    case=next(c for c in cases if c['name']=='middle_change')
    cells=[]
    for off in [-.175,.175]:
        x=(case['x_um']+off*(case['original_pair_axis']=='x'))*1e-6
        y=(case['y_um']+off*(case['original_pair_axis']=='y'))*1e-6
        cells.append((int(np.argmin(abs(g['y_m']-y))),int(np.argmin(abs(g['x_m']-x)))))
    pl,pr=[np.array([t['phase_rad'][j,i] for j,i in cells]) for t in ts]
    sign=-1 if case['original_pair_axis']=='y' else 1
    target_r=complex(sign*np.mean(np.exp(1j*pr)))
    proposals=[]
    for name,shape in [('baseline',None),('replace_62',(62.5,262.5)),('replace_75',(75,250)),('replace_125',(125,250))]:
        p=[dict(x) for x in case['pillars']]
        if shape:
            k=next(i for i,r in enumerate(lib) if (r['width_nm'],r['length_nm'])==shape)
            r=lib[k];cc=np.array([complex(r['c_real'],r['c_imag'])])
            _,rotation=choose(pl[:1],pr[:1],cc)
            p[0].update(width_nm=r['width_nm'],length_nm=r['length_nm'],theta_rad=float(rotation[0]-(np.pi/2 if case['original_pair_axis']=='y' else 0)),
                        **{key:r[key] for key in ['c_real','c_imag','a_real','a_imag']})
        model=np.mean([complex(q['c_real'],q['c_imag'])*np.exp(-2j*q['theta_rad']) for q in p])
        proposals.append(dict(**{k:v for k,v in case.items() if k not in ['name','pillars']},name=name,pillars=p,
                              original_site=case['name'],cells_yx=cells,target_r_real=target_r.real,target_r_imag=target_r.imag,
                              predicted_model_target_error=float(abs(model-target_r)**2),
                              predicted_model_phase_to_target_deg=float(np.angle(model/target_r,deg=True))))
    (OUT/'proposals.json').write_text(json.dumps(proposals,indent=2),encoding='utf-8')
    print(json.dumps(dict(global_pairs=descriptions,local_proposals=[{k:p[k] for k in ['name','predicted_model_target_error','predicted_model_phase_to_target_deg']} for p in proposals]),indent=2))

if __name__=='__main__':main()
