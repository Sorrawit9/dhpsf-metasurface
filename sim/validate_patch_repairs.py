"""Check recent local repairs in physical-orientation periodic 2x2 patches.

These are sparse enlarged-neighborhood tests, not a finite full-aperture solve.
"""
from pathlib import Path
import argparse,json
import numpy as np
from loguru import logger
import audit_neighbors as audit
from check_neighbors import verify_raster
from run_unitcell import build,flux

BASE=Path(__file__).parent;OUT=BASE/'patch_validation_2x2';OUT.mkdir(parents=True,exist_ok=True)

def proposals():
    lib=json.loads((BASE/'mapped_dhpsf/results.json').read_text())['library']
    versions={name:np.load(BASE/f'{folder}/geometry.npz') for name,folder in [('before','repaired_layout_round2'),('after','repaired_layout_round3')]}
    targets={h:np.load(BASE/'ideal_dhpsf'/f'{h}_target_phase.npz') for h in ['LCP','RCP']}
    changes=json.loads((BASE/'repaired_layout_round3/results.json').read_text())['changes']
    cases=[]
    for change in changes:
        g=versions['after'];i=int(np.argmin(abs(g['x_m']-change['x_um']*1e-6)));j=int(np.argmin(abs(g['y_m']-change['y_um']*1e-6)))
        # Preserve the original audited pair and add neighbors in the other axis.
        j0=j if change['site']=='edge_left' else j-1;i0=i
        cells=[(j0+dy,i0+dx) for dy in range(2) for dx in range(2)]
        assert all(g['aperture'][jj,ii] for jj,ii in cells)
        for version,g in versions.items():
            ids=np.full(g['aperture'].shape,-1);ids[g['aperture']]=g['library_id']
            angles=np.zeros(ids.shape);angles[g['aperture']]=g['rotation_rad'];pillars=[]
            for dy in range(2):
                for dx in range(2):
                    entry=lib[ids[j0+dy,i0+dx]];assert entry['grid_nm']==12.5
                    pillars.append(dict(cell_x=dx,cell_y=dy,width_nm=entry['width_nm'],length_nm=entry['length_nm'],
                                        theta_rad=float(angles[j0+dy,i0+dx]),**{k:entry[k] for k in ['c_real','c_imag','a_real','a_imag']}))
            tl=np.mean([np.exp(1j*targets['LCP']['phase_rad'][jj,ii]) for jj,ii in cells])
            tr=np.mean([np.exp(1j*targets['RCP']['phase_rad'][jj,ii]) for jj,ii in cells])
            cases.append(dict(name=change['site']+'_'+version,site=change['site'],version=version,pillars=pillars,cells_yx=cells,
                              x_um=float(g['x_m'][i0]*1e6),y_um=float(g['y_m'][j0]*1e6),
                              target_l_real=float(tl.real),target_l_imag=float(tl.imag),target_r_real=float(tr.real),target_r_imag=float(tr.imag)))
    return cases

def is_resolved(history):
    row=history[-1]
    if not row['passes_energy']:return False
    if row['final_max_e']<.02:return True
    if len(history)<2 or not history[-2]['passes_energy']:return False
    prior=history[-2];c0=complex(prior['measured_c_real'],prior['measured_c_imag']);c1=complex(row['measured_c_real'],row['measured_c_imag'])
    return bool(abs(np.angle(c1/c0,deg=True))<1 and abs(row['measured_cross_power']-prior['measured_cross_power'])<.005)

def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--select-only',action='store_true');args=p.parse_args()
    logger.remove();cases=proposals();verify_raster();audit.OUT=OUT
    proposal_path=OUT/'proposals.json'
    if args.resume and proposal_path.exists():assert json.loads(proposal_path.read_text())==json.loads(json.dumps(cases)), 'Proposals changed; do not reuse cached runs.'
    proposal_path.write_text(json.dumps(cases,indent=2),encoding='utf-8')
    if args.select_only:
        print(json.dumps([dict(name=c['name'],cells=c['cells_yx'],shapes=[(q['width_nm'],q['length_nm']) for q in c['pillars']]) for c in cases],indent=2));return
    hist_path=OUT/'histories.json';hist=json.loads(hist_path.read_text()) if args.resume and hist_path.exists() else {}
    cpu=json.loads((BASE/'cpu4_runtime.json').read_text());assert cpu['allowed_cpu_ids']==[0,1,2,3]
    (OUT/'simulation_cpu_runtime.json').write_text(json.dumps(cpu,indent=2),encoding='utf-8')
    (OUT/'STATUS.txt').write_text('RUNNING: three physical-orientation 2x2 periodic patches, before/after, both circular inputs, CPU4.',encoding='utf-8')
    for hand,pol in [(1,'circular'),(-1,'circular_reverse')]:
        suffix='_R' if hand==1 else '_L';ref_path=OUT/f'references{suffix}.npz'
        if args.resume and ref_path.exists():
            refs=np.load(ref_path);uniform=(refs['uniform_upstream'],);bare=(None,refs['bare_transmitted'])
        else:
            solve,eps,dims,_=build(12.5,80,pol,periods=(2,2))
            uniform=tuple(np.asarray(v) for v in solve(eps('homogeneous')));bare=tuple(np.asarray(v) for v in solve(eps('bare')))
            np.savez_compressed(ref_path,uniform_upstream=uniform[0],bare_transmitted=bare[1])
        sinc=flux(uniform[0]);tb=flux(bare[1])/sinc;assert abs(tb-4*1.46/(1+1.46)**2)<.002
        for duration in [400,800,1600,3200]:
            pending=[c for c in cases if not hist.get(c['name']+suffix) or not hist[c['name']+suffix][-1].get('resolved',False)]
            if not pending:break
            todo=[c for c in pending if not hist.get(c['name']+suffix) or hist[c['name']+suffix][-1]['duration_fs']<duration]
            if not todo:continue
            solve,eps,dims,_=build(12.5,duration,pol,periods=(2,2))
            for case in todo:
                tagged=dict(case,name=case['name']+suffix)
                row=audit.evaluate(tagged,solve,eps,dims,uniform,bare,sinc,tb,duration,input_hand=hand)
                history=hist.setdefault(tagged['name'],[]);history.append(row);row['resolved']=is_resolved(history)
                target=complex(row['target_r_real'],row['target_r_imag']) if hand==1 else complex(row['target_l_real'],row['target_l_imag'])
                measured=complex(row['measured_c_real'],row['measured_c_imag'])
                row['target_complex_error']=float(abs(measured-target)**2);row['phase_to_target_deg']=float(np.angle(measured/target,deg=True))
                hist_path.write_text(json.dumps(hist,indent=2),encoding='utf-8')
                print(json.dumps({k:row[k] for k in ['name','duration_fs','passes_energy','resolved','target_complex_error','energy_balance','final_max_e','runtime_s']}),flush=True)
    final=[hist[c['name']+s][-1] for c in cases for s in ['_R','_L']];summaries=[]
    for site in dict.fromkeys(c['site'] for c in cases):
        metrics={}
        for version in ['before','after']:
            rows=[r for r in final if r['site']==site and r['version']==version];assert len(rows)==2
            metrics[version]=dict(valid=all(r['passes_energy'] and r['resolved'] for r in rows),
                                  joint_target_error=float(np.mean([r['target_complex_error'] for r in rows])),
                                  target_error_by_hand={str(r['input_hand']):r['target_complex_error'] for r in rows})
        before,after=metrics['before'],metrics['after'];nonworsening=all(after['target_error_by_hand'][h]<=before['target_error_by_hand'][h]+1e-4 for h in ['1','-1'])
        summaries.append(dict(site=site,metrics=metrics,nonworsening_both_inputs=nonworsening,
                              supported_in_2x2=bool(before['valid'] and after['valid'] and nonworsening and after['joint_target_error']<before['joint_target_error']-.005),
                              reduction_percent=100*(1-after['joint_target_error']/before['joint_target_error'])))
    result=dict(cases=final,sites=summaries,unresolved=[r['name'] for r in final if not r['resolved']],
                method='Three physical-orientation periodic 2x2 patches, 12.5 nm grid, before/after recent three edge repairs, both circular inputs.',
                limits=['Sparse periodic four-pillar neighborhoods; not a finite full-lens Maxwell solve.',
                        'Assumed lossless material indices; normal incidence; rotation rasterization and finite duration remain sources of error.',
                        'Normal transmitted diffraction-order field error; not focal efficiency.'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (OUT/'STATUS.txt').write_text('SIMULATION FINISHED; awaiting verification and layout decision.',encoding='utf-8')
    print('PATCH_VALIDATION_FINISHED '+json.dumps(summaries),flush=True)
if __name__=='__main__':main()
