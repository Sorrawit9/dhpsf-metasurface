"""Confirm final screening and package the already computed, identical design."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B=Path(__file__).parent;R=B/'leakage_search_20261015';D=R/'design'

def signature(v):
    keys=['width_nm','length_nm','grid_nm','c_real','c_imag','a_real','a_imag']
    value=dict(library=[[r.get(k) for k in keys] for r in v['library']],weight=v.get('mapping_leakage_weight',0.))
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def main():
    latest=json.loads((R/'validated_library.json').read_text());used=json.loads((D/'library.json').read_text())
    assert signature(latest)==signature(used),'Selected coefficients or mapping weight changed: run finish_leakage_design.py before finalizing.'
    fine=json.loads((R/'fine400/results.json').read_text());assert sum(r['kind']=='pillar' for r in fine)==3
    calibration=json.loads((R/'source_calibration.json').read_text());assert calibration['passes'] and calibration['co_pass']
    outcome=json.loads((R/'FINAL_RESULTS.json').read_text());quality=[]
    for ch in ['LCP','RCP']:
        rows=json.loads((R/'design_edge_energy'/f'{ch}_apertures.json').read_text())
        p95=float(np.percentile([abs(r['registration']['rotation_deg']) for r in rows],95))
        rmse=float(np.percentile([r['registration']['normalized_rmse_after'] for r in rows],95))
        assert p95<1 and rmse<.02 and all(r['registration']['converged'] and not r['registration']['fit_at_rigid_bound'] for r in rows)
        quality.append(dict(channel=ch,count=len(rows),p95_abs_rotation_from_ideal_deg=p95,p95_template_rmse_fraction_of_peak=rmse))
    if not (D/'library_used_during_simulation.json').exists():
        (D/'library_used_during_simulation.json').write_text(json.dumps(used,indent=2))
    outcome.update(final_screening_complete=True,selected_physical_signature=signature(latest),
                   latest_validation_sha256=hashlib.sha256((R/'validated_library.json').read_bytes()).hexdigest(),
                   selection_metadata_refreshed_without_resimulation=True,PSF_shape_screen=quality,
                   qualified_new_shapes=[[r['width_nm'],r['length_nm']] for r in latest['qualified_additions']],
                   selected_new_shapes=[[r['width_nm'],r['length_nm']] for r in latest['accepted_additions']],
                   screening=dict(coarse_400fs_shapes=8,coarse_800fs_shapes=5,fine_6p25nm_400fs_shapes=3))
    (D/'library.json').write_text(json.dumps(latest,indent=2));(R/'FINAL_RESULTS.json').write_text(json.dumps(outcome,indent=2))
    lines=['# Completed leakage-reduction simulation iteration','',
           '**Result: improved reconstructed optical model. This is not fabrication qualification or experimental-chip validation.**','',
           'Four CPU cores throughout. Screened eight circular-input unit-cell cases (including one baseline control), repeated five at 800 fs, and checked three at 6.25 nm with geometry preserved. Two new shapes passed the finite acceptance gates; the best screened lookup uses one new shape, 75 x 262.5 nm. Height remains 1000 nm and pitch 350 nm.',
           '', 'The mapping objective now adds a co-polarized-power penalty of weight 2 to the original joint complex-field error. The finite screen tested weights 0, 0.5, 1 and 2, retained phase RMS <=12 degrees, and ranked desired pupil-mode overlap. This is a design heuristic, not a proof of global optimality. The final energy comparison uses actual propagated images, not that proxy.',
           '', '| Channel | Useful light before | Useful light after | Gain (percentage points) | Leakage before | Leakage after |','|---|---:|---:|---:|---:|---:|']
    for v in outcome['comparison']:
        lines.append(f'| {v["channel"]} | {100*v["before"]["useful_cross"]:.2f}% | {100*v["after"]["useful_cross"]:.2f}% | {v["useful_gain_percentage_points"]:+.2f} | {100*v["before"]["co_leakage"]:.2f}% | {100*v["after"]["co_leakage"]:.2f}% |')
    lines+=['','Same definition in both models: union of two ideal-reference disks of radius 4 um per complete aperture, 1.67 um camera pixels with fractional-area ROI weights, divided by scalar incident norm over the entire 1.44 mm chip. RCP useful light excludes 72 partial edge windows. Other converted light increases slightly: the reduction in leakage is not entirely converted into useful spot energy.',
            '', '## PSF shape checks','', '| Channel | Complete apertures | 95th-percentile absolute differential rotation | 95th-percentile template RMSE / peak |','|---|---:|---:|---:|']
    for q in quality:lines.append(f'| {q["channel"]} | {q["count"]} | {q["p95_abs_rotation_from_ideal_deg"]:.3f} deg | {q["p95_template_rmse_fraction_of_peak"]:.4f} |')
    lines+=['','All 613 template fits converged. The 2% peak-normalized RMS and 1-degree differential-rotation gates are operational shape screens, not detector-noise or decoder-accuracy validation. Synthetic 0, 1 and 9.4-degree phase ramps were propagated in LCP, RCP and LP; normal-incidence Jones responses were held fixed, so this does not validate the paper angular dynamic range.',
            '', '## Candidate decisions','', '| Shape (nm) | Temporal gate | Fine-grid gate | Selected |','|---|---|---|---|']
    selected={(r['width_nm'],r['length_nm']) for r in latest['accepted_additions']}
    for r in latest['checks']:lines.append(f'| {r["width_nm"]:g} x {r["length_nm"]:g} | {r["temporal_pass"]} | {r["finer_grid_pass"]} | {(r["width_nm"],r["length_nm"]) in selected} |')
    lines+=['','87.5 x 250 nm passed the unit-cell screens but was not selected by the joint pupil-mode/leakage tradeoff. 100 x 262.5 nm retains a final field of 0.0524 on the fine grid and fails the declared 0.02 settling screen; it is excluded, not declared physically unusable.',
            '', '## What remains unverified','',
            '- SiNx index 2.0 and silica index 1.46 are assumed and lossless; no measured film dispersion was supplied.',
            '- Temporal stability uses coarse-grid 400/800 fs comparisons. Fine-grid entries have one 400 fs run plus an energy/low-tail screen; this is not asymptotic temporal convergence.',
            '- Mesh checks apply to new unit cells. The inherited baseline library uses its existing mixed-grid validation; whole-chip optical grid/FFT refinement and new Maxwell neighborhood checks were not run in this iteration.',
            '- Whole-chip optics use a local Jones effective pupil and scalar angular spectrum. All-post coupling, the glass/adhesive package, detector noise and a wavefront decoder remain unvalidated.',
            '', '## Files and reproducibility','',
            '- `design/effective_chip_pupil.npz`: full reconstructed geometry draft via axis, library IDs and rotations; `design/library.json` supplies dimensions and complex coefficients.',
            '- `design/library_used_during_simulation.json`: original validation metadata used by the optical run. The final metadata were refreshed only after an exact coefficient-and-mapping signature match; no physical parameters changed.',
            '- `FINAL_VERIFICATION.json`, `validated_library.json`, `source_calibration.json`, `fine400/`, `long800/`, `screen400/`: evidence and raw fields.',
            '- `design_edge_energy/`: all-aperture and energy results. Baseline files remain untouched; `accepted_one_shape/` preserves the intermediate zero-penalty design.',
            '', 'No simulation remains running for this iteration. No fabrication-ready GDS or measured-efficiency claim.']
    (R/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained');x=np.arange(2)
    for ax,key,title in [(axes[0],'useful_cross','Useful light: fixed 4 um spot disks'),(axes[1],'co_leakage','Unconverted-polarization leakage')]:
        for shift,label,part in [(-.18,'Original','before'),(.18,'Improved','after')]:
            values=[100*v[part][key] for v in outcome['comparison']];bars=ax.bar(x+shift,values,width=.36,label=label)
            ax.bar_label(bars,fmt='%.1f%%',padding=3,fontsize=9)
        ax.set(xticks=x,xticklabels=['LCP','RCP'],ylabel='Incident scalar norm (%)',title=title,ylim=(0,65 if key=='useful_cross' else 28));ax.legend()
    fig.suptitle('Same chip targets and energy definition / optical-model prediction')
    fig.savefig(R/'before_after.png',dpi=180);plt.close(fig)
    with (R/'STATUS.md').open('a',encoding='utf-8') as f:f.write('\n## Iteration closed\n\nAll planned screen/long/fine runs completed. Final qualified selection and mapping are in validated_library.json; coefficient+weight signature matches the propagated design. See FINAL_REPORT.md and FINAL_VERIFICATION.json. No jobs remain running.\n')
    print(json.dumps(dict(selected=outcome['selected_new_shapes'],weight=latest['mapping_leakage_weight'],quality=quality,physical_signature_match=True),indent=2))

if __name__=='__main__':main()
