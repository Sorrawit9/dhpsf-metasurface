"""Verify round-3 physical screening and preserve earlier accepted geometry."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).parent;OUT=B/'local_repairs_round3'
def main():
    r=json.loads((OUT/'fdtd/results.json').read_text())
    assert len(r['cases'])==12 and len(r['sites'])==3
    assert all(x['passes_energy'] and x['resolved'] for x in r['cases'])
    assert all(abs(x['field_power_vs_flux_error'])<.005 for x in r['cases'])
    summaries=[];expected_cells=[]
    for s in r['sites']:
        baseline=next(x for x in s['comparisons'] if x['proposal']=='baseline')
        chosen=next(x for x in s['comparisons'] if x['proposal']==s['selected_proposal'])
        accepted=s['improves_both_input_average'] and s['selected_proposal']!='baseline'
        if accepted:
            assert chosen['valid'] and chosen['nonworsening_both_inputs']
            assert all(chosen['target_error_by_hand'][h]<=baseline['target_error_by_hand'][h]+1e-4 for h in ['1','-1'])
            row=next(x for x in r['cases'] if x['site']==s['site'] and x['proposal']==s['selected_proposal'] and x.get('input_hand',1)==1)
            original=next(x for x in r['cases'] if x['site']==s['site'] and x['proposal']=='baseline' and x.get('input_hand',1)==1)
            for cell,p,q in zip(row['cells_yx'],row['pillars'],original['pillars']):
                if (p['width_nm'],p['length_nm'])!=(q['width_nm'],q['length_nm']):expected_cells.append(cell)
        summaries.append(dict(site=s['site'],accepted=accepted,selected=s['selected_proposal'],
                              baseline_error=baseline['joint_target_error'],selected_error=chosen['joint_target_error'],
                              reduction_percent=100*(1-chosen['joint_target_error']/baseline['joint_target_error']),
                              baseline_by_hand=baseline['target_error_by_hand'],selected_by_hand=chosen['target_error_by_hand']))
    g0=np.load(B/'mapped_dhpsf/mapped_geometry.npz');g1=np.load(B/'repaired_layout_round2/geometry.npz');g2=np.load(B/'repaired_layout_round3/geometry.npz')
    assert np.array_equal(g1['aperture'],g2['aperture']);mask=g1['aperture']
    old=g1['library_id']!=g0['library_id'];new=g2['library_id']!=g1['library_id']
    assert int(old.sum())==3 and int(new.sum())==len(expected_cells)
    assert np.array_equal(g1['library_id'][old],g2['library_id'][old])
    assert np.array_equal(g1['rotation_rad'][old],g2['rotation_rad'][old])
    changed=np.zeros(mask.shape,bool);changed[mask]=new
    assert set(map(tuple,np.argwhere(changed)))==set(map(tuple,expected_cells))
    with (B/'repaired_layout_round3/pillar_layout.csv').open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
    assert len(rows)==41073
    assert all(60<=float(x['width_nm'])<=270 and 60<=float(x['length_nm'])<=270 and 0<=float(x['rotation_deg'])<180 for x in rows)
    cpu=json.loads((OUT/'simulation_cpu_runtime.json').read_text());assert cpu['allowed_cpu_ids']==[0,1,2,3] and cpu['affinity_verified']
    wf=json.loads((B/'wavefront_test/repaired_round3/results.json').read_text())
    assert len(wf['cases'])==30 and len(wf['camera_cases'])==30
    assert wf['curvature_cases_with_two_lobes']==16 and wf['unfiltered_curvature_cases_with_two_lobes']==16
    assert wf['max_tilt_shift_error_um']<.2 and wf['unfiltered_max_tilt_shift_error_um']<.2
    verification=dict(status='PASS',cpu_cores=4,validated_local_cases=12,new_changed_pillars=int(new.sum()),
                      total_changed_pillars=int((g2['library_id']!=g0['library_id']).sum()),previous_changes_preserved=True,
                      sites=summaries,forward_model_cases=60,max_tilt_shift_error_um=wf['max_tilt_shift_error_um'])
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');x=np.arange(len(summaries));width=.34
    ax.bar(x-width/2,[s['baseline_error'] for s in summaries],width,label='Before',color='#97a6b9')
    ax.bar(x+width/2,[s['selected_error'] for s in summaries],width,label='Selected after both-input test',color='#2464dc')
    for i,s in enumerate(summaries):ax.text(i,max(s['baseline_error'],s['selected_error'])*1.07,f"{s['reduction_percent']:.1f}% lower" if s['accepted'] else 'Kept original',ha='center',fontsize=10)
    ax.set_xticks(x,['Left edge','Top edge','Right edge']);ax.set_ylabel('Mean squared complex-field target error (lower is better)')
    ax.set_title('Local periodic-pair repair comparison / 12.5 nm mesh\nBoth circular inputs; not whole-lens efficiency');ax.legend();ax.set_ylim(0,max(s['baseline_error'] for s in summaries)*1.3);ax.grid(axis='y',alpha=.15)
    fig.savefig(OUT/'repair_comparison.png',dpi=160);plt.close(fig)
    lines=['# Local repair round 3','', 'Used CPU affinity 0-3 (four cores). Compared three edge pairs using both circular inputs; original R baselines reused from the completed audit.', '', '| Site | Selected | Before error | After error | Reduction |','|---|---|---:|---:|---:|']
    lines += [f"| {s['site']} | {s['selected']} | {s['baseline_error']:.6f} | {s['selected_error']:.6f} | {s['reduction_percent']:.2f}% |" for s in summaries]
    lines += ['',f"New changed pillars: {int(new.sum())}; total changes from original: {verification['total_changed_pillars']}. Earlier three changes preserved exactly.", '', 'Error is squared complex-field distance to the desired mean field, including amplitude and phase. Acceptance requires energy closure, settling and no worse target error for either input. Smaller error does not guarantee greater transmitted power.', '', 'The full-aperture Jones/Fresnel forward model was rerun on the exported layout: 30 cross-polarized and 30 unfiltered-intensity probes. All 16 curvature probes retain two tracked lobes; tilt tracking error is below 0.2 micrometres. This model still uses isolated-post coefficients; it does not import local neighbor correction into a full-lens Maxwell model.', '', 'Limits: periodic two-pillar neighborhoods, 12.5 nm raster, assumed lossless material indices, sparse selected locations, normal-incidence pillar responses. No experimental validation, detector pixels/noise or decoder. Whole-lens efficiency remains unvalidated.', '', 'Output: ../repaired_layout_round3/pillar_layout.csv. Verification: verification.json.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'STATUS.txt').write_text('COMPLETE: both-input edge comparisons, accepted-only layout export and local-model forward response verified.',encoding='utf-8')
    print(json.dumps(verification,indent=2))
if __name__=='__main__':main()
