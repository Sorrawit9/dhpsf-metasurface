"""Accept additions only after explicit temporal and geometry-preserving mesh checks."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
from analyse_leakage_search import extract,evaluate

B=Path(__file__).parent;ROOT=B/'leakage_search_20261015'

def angle_difference(a,b):
    ca=complex(a['c_real'],a['c_imag']);cb=complex(b['c_real'],b['c_imag'])
    return float(abs(np.degrees(np.angle(ca/cb))))

def main():
    cfg=dict(energy_error_max=.005,temporal_power_change_max=.005,temporal_phase_drift_max_deg=2.,
             coarse_fine_power_change_max=.02,coarse_fine_phase_drift_max_deg=5.,fine_remaining_field_max=.02,
             note='Finite acceptance tolerances for this exploratory iteration, not proof of asymptotic convergence or measured-film accuracy.')
    sets={}
    for name in ['screen400','long800','fine400']:
        folder=ROOT/name
        if (folder/'results.json').exists() or (folder/'results_dx12.5.json').exists():
            sets[name]={(r['width_nm'],r['length_nm']):r for r in extract(folder)}
        else:sets[name]={}
    base=json.loads((B/'mapped_dhpsf/results.json').read_text())['library'];oldshapes={(r['width_nm'],r['length_nm']) for r in base}
    records=[];accepted=[]
    for shape,short in sets['screen400'].items():
        if shape in oldshapes:continue
        long=sets['long800'].get(shape);fine=sets['fine400'].get(shape)
        r=dict(width_nm=shape[0],length_nm=shape[1],temporal_pass=False,finer_grid_pass=False,accepted=False)
        if long:
            r.update(temporal_cross_change=abs(long['cross_power']-short['cross_power']),temporal_co_change=abs(long['co_power']-short['co_power']),
                     temporal_phase_drift_deg=angle_difference(long,short))
            r['temporal_pass']=bool(short['energy_pass'] and long['energy_pass'] and max(r['temporal_cross_change'],r['temporal_co_change'])<.005 and r['temporal_phase_drift_deg']<2)
        if fine:
            r.update(coarse_fine_cross_change=abs(fine['cross_power']-short['cross_power']),coarse_fine_co_change=abs(fine['co_power']-short['co_power']),
                     coarse_fine_phase_drift_deg=angle_difference(fine,short),fine_energy_error=fine['energy_error'])
            r['fine_remaining_field']=fine['final_max_e']
            r['finer_grid_pass']=bool(fine['energy_pass'] and short['energy_pass'] and fine['final_max_e']<.02 and max(r['coarse_fine_cross_change'],r['coarse_fine_co_change'])<.02 and r['coarse_fine_phase_drift_deg']<5)
        r['accepted']=r['temporal_pass'] and r['finer_grid_pass']
        if r['accepted']:
            row=dict(fine,accepted=True,validation=r,note='Fine-grid circular Jones response, with coarse temporal stability, coarse-fine sensitivity and a low-remaining-field screen. Fine-grid duration itself has only one run.');accepted.append(row)
        records.append(r)
    baseline=evaluate(base);subsets=[];best=[];best_score=-1;best_weight=0.
    for n in range(1,len(accepted)+1):
        for subset in combinations(accepted,n):
            for weight in [0.,.5,1.,2.]:
                metric=evaluate(base+list(subset),weight);score=min(metric['desired_pupil_mode_overlap_LCP'],metric['desired_pupil_mode_overlap_RCP'])
                subsets.append(dict(shapes=[[r['width_nm'],r['length_nm']] for r in subset],mapping_weight=weight,mode_overlap_proxy=score,mean_co_power=metric['mean_co_power'],phase_RMS_deg=metric['phase_RMS_deg']))
                if metric['mean_co_power']<baseline['mean_co_power'] and metric['phase_RMS_deg']<=12 and score>best_score:best=list(subset);best_score=score;best_weight=weight
    result=dict(criteria=cfg,checks=records,qualified_additions=accepted,accepted_additions=best,library=base+best,
                baseline=baseline,expanded=evaluate(base+best,best_weight),subset_screen=subsets,mapping_leakage_weight=best_weight,
                selection_note='Qualified subsets and leakage weights [0,0.5,1,2] ranked by the lower desired pupil-mode overlap power, with co leakage below baseline and phase RMS <=12 deg. This is a screening proxy; whole-chip fixed-ROI energy must still improve both channels.',
                limitations=['n(SiNx)=2 and n(silica)=1.46 remain assumed and lossless.',
                             'The baseline library retains its existing mixed-grid validation; this iteration checks new additions only.',
                             'The fine-grid 400 fs duration is not separately doubled. Do not claim fully converged Maxwell response.'])
    (ROOT/'validated_library.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
