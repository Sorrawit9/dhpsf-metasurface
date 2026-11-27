"""Test local replacements against actual complex-field targets, both inputs.

Replacing a high-contrast neighbor is a hypothesis. Select using Maxwell target
error; do not select merely because the independent-cell model looks better.
"""
from pathlib import Path
import json,time,argparse
import numpy as np
from loguru import logger
import audit_neighbors as audit
from run_unitcell import build,flux
from map_dual_mask import choose

BASE=Path(__file__).parent;OUT=BASE/'local_repairs/fdtd';OUT.mkdir(exist_ok=True,parents=True)

def proposals():
    allcases=json.loads((BASE/'neighbor_audit/selected_cases.json').read_text())
    g=np.load(BASE/'mapped_dhpsf/mapped_geometry.npz')
    lib=json.loads((BASE/'mapped_dhpsf/results.json').read_text())['library']
    ts=[np.load(BASE/'ideal_dhpsf'/f'{ch}_target_phase.npz') for ch in ['LCP','RCP']]
    result=[]
    for site in ['middle_change','middle_lower']:
        original=next(c for c in allcases if c['name']==site);cells=[]
        for off in [-.175,.175]:
            x=(original['x_um']+off*(original['original_pair_axis']=='x'))*1e-6
            y=(original['y_um']+off*(original['original_pair_axis']=='y'))*1e-6
            cells.append((int(np.argmin(abs(g['y_m']-y))),int(np.argmin(abs(g['x_m']-x)))))
        pl,pr=[np.array([t['phase_rad'][j,i] for j,i in cells]) for t in ts]
        rotation=original['original_pair_axis']=='y';sign=-1 if rotation else 1
        options=[('baseline',None),('replace_62',(62.5,262.5)),('replace_75',(75,250))] if site=='middle_change' else [('baseline',None),('uniform_125',(125,250)),('uniform_137',(137.5,250))]
        for label,geometry in options:
            scene=[dict(p) for p in original['pillars']]
            if site=='middle_change':assert (scene[0]['width_nm'],scene[0]['length_nm'])==(137.5,250.)
            if geometry:
                entry=next(r for r in lib if (r['width_nm'],r['length_nm'])==geometry)
                cc=np.array([complex(entry['c_real'],entry['c_imag'])])
                for cell in ([0] if site=='middle_change' else [0,1]):
                    _,theta=choose(pl[cell:cell+1],pr[cell:cell+1],cc)
                    scene[cell].update(width_nm=entry['width_nm'],length_nm=entry['length_nm'],theta_rad=float(theta[0]-(np.pi/2 if rotation else 0)),
                                       **{k:entry[k] for k in ['c_real','c_imag','a_real','a_imag']})
            tl=complex(sign*np.mean(np.exp(1j*pl)));tr=complex(sign*np.mean(np.exp(1j*pr)))
            result.append(dict(**{k:v for k,v in original.items() if k not in ['name','pillars']},name=f'{site}_{label}',
                               site=site,proposal=label,pillars=scene,cells_yx=cells,
                               target_l_real=tl.real,target_l_imag=tl.imag,target_r_real=tr.real,target_r_imag=tr.imag))
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    logger.remove();cases=proposals();audit.OUT=OUT
    (OUT/'proposals.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
    audit_result=json.loads((BASE/'neighbor_audit/results.json').read_text())
    original_audit=audit_result['cases']
    rows=[];hist=json.loads((OUT/'histories.json').read_text()) if args.resume and (OUT/'histories.json').exists() else {}
    # Original R-input results already exist; reuse their fully normalized data.
    for case in cases:
        if case['proposal']!='baseline':continue
        row=dict(next(r for r in original_audit if r['name']==case['site']))
        row.update(**case,input_hand=1,resolved=case['site'] not in audit_result['unresolved']);rows.append(row);hist[case['name']+'_R']=[row]
    for hand,polarization in [(1,'circular'),(-1,'circular_reverse')]:
        if hand==1:
            ref=np.load(BASE/'neighbor_audit/references.npz');uniform=(ref['uniform_upstream'],);bare=(None,ref['bare_transmitted'])
        else:
            solve,eps,dims,_=build(12.5,80,polarization,periods=(2,1))
            uniform=tuple(np.asarray(v) for v in solve(eps('homogeneous')));bare=tuple(np.asarray(v) for v in solve(eps('bare')))
        sinc=flux(uniform[0]);tb=flux(bare[1])/sinc
        suffix='_R' if hand==1 else '_L'
        pending=[c for c in cases if (hand==-1 or c['proposal']!='baseline') and not (hist.get(c['name']+suffix) and hist[c['name']+suffix][-1].get('resolved',False))]
        for duration in [400,800,1600,3200]:
            if not pending:break
            todo=[c for c in pending if not hist.get(c['name']+suffix) or hist[c['name']+suffix][-1]['duration_fs']<duration]
            if not todo:continue
            solve,eps,dims,_=build(12.5,duration,polarization,periods=(2,1))
            for case in todo:
                tagged=dict(case);tagged['name']=case['name']+('_R' if hand==1 else '_L')
                row=audit.evaluate(tagged,solve,eps,dims,uniform,bare,sinc,tb,duration,input_hand=hand)
                hs=hist.setdefault(tagged['name'],[]);hs.append(row)
                stable=False
                if len(hs)>1 and hs[-2]['passes_energy']:
                    cp=complex(hs[-2]['measured_c_real'],hs[-2]['measured_c_imag']);cn=complex(row['measured_c_real'],row['measured_c_imag'])
                    stable=abs(np.angle(cn/cp,deg=True))<1 and abs(row['measured_cross_power']-hs[-2]['measured_cross_power'])<.005
                resolved=row['passes_energy'] and (row['final_max_e']<.02 or stable)
                row['resolved']=bool(resolved)
                (OUT/'histories.json').write_text(json.dumps(hist,indent=2),encoding='utf-8')
                print(json.dumps(dict(name=row['name'],duration_fs=duration,phase_to_library_deg=row['phase_difference_deg'],energy_pass=row['passes_energy'],resolved=resolved)),flush=True)
            pending=[c for c in cases if (hand==-1 or c['proposal']!='baseline') and not (hist.get(c['name']+suffix) and hist[c['name']+suffix][-1].get('resolved',False))]
    # Canonical names allow paired R/L comparison; retain every history window.
    final=[h[-1] for h in hist.values()]
    for row in final:
        target=complex(row['target_r_real'],row['target_r_imag']) if row.get('input_hand',1)==1 else complex(row['target_l_real'],row['target_l_imag'])
        measured=complex(row['measured_c_real'],row['measured_c_imag'])
        row['target_complex_error']=float(abs(measured-target)**2)
        row['phase_to_target_deg']=float(np.angle(measured/target,deg=True))
    summaries=[]
    for site in ['middle_change','middle_lower']:
        labels={r['proposal'] for r in final if r['site']==site};comparisons=[]
        for proposal in labels:
            tests=[r for r in final if r['site']==site and r['proposal']==proposal]
            assert len(tests)==2
            valid=all(r['passes_energy'] and r.get('resolved',True) for r in tests)
            comparisons.append(dict(proposal=proposal,joint_target_error=float(np.mean([r['target_complex_error'] for r in tests])),valid=valid,
                                    target_error_by_hand={str(r.get('input_hand',1)):r['target_complex_error'] for r in tests},
                                    phase_to_target_by_hand={str(r.get('input_hand',1)):r['phase_to_target_deg'] for r in tests}))
        baseline=next(c for c in comparisons if c['proposal']=='baseline')
        for c in comparisons:
            c['nonworsening_both_inputs']=all(c['target_error_by_hand'][hand]<=baseline['target_error_by_hand'][hand]+1e-4 for hand in ['1','-1'])
        valid=[c for c in comparisons if c['valid'] and c['nonworsening_both_inputs']]
        best=min(valid,key=lambda c:c['joint_target_error']) if valid else baseline
        summaries.append(dict(site=site,comparisons=comparisons,selected_proposal=best['proposal'],
                              improves_both_input_average=bool(baseline['valid'] and best['valid'] and best['nonworsening_both_inputs'] and best['joint_target_error']<baseline['joint_target_error']-.005)))
    result=dict(cases=final,sites=summaries,method='Actual normal-order complex-field error to both target circular channels. Sparse local changes only.')
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('REPAIRS_FINISHED '+json.dumps(summaries),flush=True)

if __name__=='__main__':main()
