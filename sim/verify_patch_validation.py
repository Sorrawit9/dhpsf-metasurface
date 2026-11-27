"""Verify sparse 2x2 screening, accepted-only export, and forward response."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).parent;OUT=BASE/'patch_validation_2x2'
def main():
    method=json.loads((OUT/'METHOD.json').read_text())
    assert all(hashlib.sha256((BASE/f).read_bytes()).hexdigest()==digest for f,digest in method['sha256'].items()), 'Solver or input files changed since recorded settings.'
    result=json.loads((OUT/'results.json').read_text());assert len(result['cases'])==12 and len(result['sites'])==3
    assert not result['unresolved'];assert all(r['passes_energy'] and r['resolved'] for r in result['cases'])
    assert all(abs(r['energy_balance']-1)<.005 and abs(r['field_power_vs_flux_error'])<.005 for r in result['cases'])
    histories=json.loads((OUT/'histories.json').read_text())
    for rows in histories.values():
        final=rows[-1]
        if final['final_max_e']>=.02:
            assert len(rows)>1 and rows[-2]['passes_energy']
            a,b=[complex(r['measured_c_real'],r['measured_c_imag']) for r in rows[-2:]]
            assert abs(np.angle(b/a,deg=True))<1 and abs(final['measured_cross_power']-rows[-2]['measured_cross_power'])<.005
    for r in result['cases']:
        target=complex(r['target_r_real'],r['target_r_imag']) if r['input_hand']==1 else complex(r['target_l_real'],r['target_l_imag'])
        measured=complex(r['measured_c_real'],r['measured_c_imag'])
        assert np.isclose(abs(measured-target)**2,r['target_complex_error'],rtol=1e-10)
    accepted={s['site'] for s in result['sites'] if s['supported_in_2x2']}
    for s in result['sites']:
        if s['site'] in accepted:
            before,after=s['metrics']['before'],s['metrics']['after']
            assert before['valid'] and after['valid'] and after['joint_target_error']<before['joint_target_error']-.005
            assert all(after['target_error_by_hand'][h]<=before['target_error_by_hand'][h]+1e-4 for h in ['1','-1'])
    original=np.load(BASE/'mapped_dhpsf/mapped_geometry.npz');prior=np.load(BASE/'repaired_layout_round2/geometry.npz');new=np.load(BASE/'repaired_layout_2x2_screened/geometry.npz')
    assert np.array_equal(prior['aperture'],new['aperture'])
    previous=prior['library_id']!=original['library_id'];added=new['library_id']!=prior['library_id']
    assert int(previous.sum())==3 and int(added.sum())==len(accepted)
    assert np.array_equal(prior['library_id'][previous],new['library_id'][previous]);assert np.array_equal(prior['rotation_rad'][previous],new['rotation_rad'][previous])
    ids=np.full(new['aperture'].shape,-1);ids[new['aperture']]=new['library_id'];theta=np.zeros(ids.shape);theta[new['aperture']]=new['rotation_rad']
    lib=json.loads((BASE/'mapped_dhpsf/results.json').read_text())['library']
    for r in result['cases']:
        if r['site'] not in accepted or r['version']!='after':continue
        for (j,i),p in zip(r['cells_yx'],r['pillars']):
            entry=lib[ids[j,i]];assert (entry['width_nm'],entry['length_nm'])==(p['width_nm'],p['length_nm'])
            assert abs(np.angle(np.exp(2j*(theta[j,i]-p['theta_rad']))))<1e-10
    with (BASE/'repaired_layout_2x2_screened/pillar_layout.csv').open(encoding='utf-8') as f:layout=list(csv.DictReader(f))
    assert len(layout)==41073;assert all(0<=float(r['rotation_deg'])<180 for r in layout)
    cpu=json.loads((OUT/'simulation_cpu_runtime.json').read_text());assert cpu['allowed_cpu_ids']==[0,1,2,3] and cpu['affinity_verified']
    wave=json.loads((BASE/'wavefront_test/2x2_screened/results.json').read_text())
    assert len(wave['cases'])==30 and len(wave['camera_cases'])==30
    assert wave['curvature_cases_with_two_lobes']==16 and wave['unfiltered_curvature_cases_with_two_lobes']==16
    assert wave['max_tilt_shift_error_um']<.2 and wave['unfiltered_max_tilt_shift_error_um']<.2
    verification=dict(status='PASS',cpu_cores=4,local_maxwell_cases=12,accepted_2x2_sites=sorted(accepted),total_changed_pillars=int((new['library_id']!=original['library_id']).sum()),previous_three_changes_preserved=True,forward_model_cases=60,max_tilt_tracking_error_um=wave['max_tilt_shift_error_um'])
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');x=np.arange(3);w=.34
    before=[s['metrics']['before']['joint_target_error'] for s in result['sites']];after=[s['metrics']['after']['joint_target_error'] for s in result['sites']]
    ax.bar(x-w/2,before,w,label='Before',color='#97a6b9');ax.bar(x+w/2,after,w,label='After one-pillar repair',color='#2464dc')
    for i,s in enumerate(result['sites']):ax.text(i,max(before[i],after[i])*1.06,f"{s['reduction_percent']:.1f}% lower" if s['reduction_percent']>0 else f"{-s['reduction_percent']:.1f}% higher",ha='center')
    ax.set_xticks(x,['Left edge','Top edge','Right edge']);ax.set_ylabel('Mean squared complex-field target error (lower is better)');ax.set_title('Enlarged-neighborhood check: four pillars per patch\nBoth circular inputs; periodic 2x2, not full-lens efficiency');ax.grid(axis='y',alpha=.15);ax.legend();ax.set_ylim(0,max(before+after)*1.3)
    fig.savefig(OUT/'patch_comparison.png',dpi=160);plt.close(fig)
    lines=['# Enlarged-neighborhood validation','', 'Three physical-orientation 2x2 patches from the lens layout. Before/after the recent edge repairs, both circular inputs, 12.5 nm grid, CPU4. Twelve actual Maxwell cases; no pair data substituted.', '', '| Site | Before squared field error | After | Reduction | Both-input acceptance |','|---|---:|---:|---:|---|']
    for s in result['sites']:lines.append(f"| {s['site']} | {s['metrics']['before']['joint_target_error']:.6f} | {s['metrics']['after']['joint_target_error']:.6f} | {s['reduction_percent']:.2f}% | {'Supported' if s['supported_in_2x2'] else 'Not supported'} |")
    lines += ['',f"Accepted recent sites: {', '.join(sorted(accepted)) or 'none'}. Screened export contains {verification['total_changed_pillars']} changes from the original; previous three center/middle changes remain pair-only validated.", '', 'Acceptance requires energy closure within 0.5%, settled-field screening (tail below 0.02 or two energy-valid windows with phase drift below one degree and cross-power drift below 0.5 percentage points), reduced mean squared target field error, and no worse individual circular channel.', '', 'The screened layout was rerun through 30 cross-polarized and 30 unfiltered-intensity local Jones/Fresnel probes. Curvature retains two tracked lobes in all 16 curvature probes; tilt tracking residual below 0.2 micrometres. This is a forward-model check using isolated-cell coefficients, not a full-lens Maxwell or experimental efficiency measurement.', '', 'The patches repeat periodically. A single 2x2 placement around each repair does not establish behavior with every surrounding neighbor or with a finite lens edge. Material indices are assumed lossless values; mesh/rotation staircasing remains. No detector pixel integration, noise or decoder.', '', 'Screened layout: ../repaired_layout_2x2_screened/pillar_layout.csv. Results and raw fields remain in this folder.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'STATUS.txt').write_text('COMPLETE: enlarged neighborhood tests, accepted-only layout export and forward checks verified.',encoding='utf-8')
    print(json.dumps(verification,indent=2))
if __name__=='__main__':main()

