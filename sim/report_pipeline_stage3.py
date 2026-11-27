"""Consolidate the audit, verified local repairs and forward wavefront probes."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).parent;OUT=BASE/'stage3_summary';OUT.mkdir(exist_ok=True)
def main():
    audit=json.loads((BASE/'neighbor_audit/summary.json').read_text())
    repairs=json.loads((BASE/'local_repairs/fdtd/results.json').read_text())
    layout=json.loads((BASE/'repaired_layout/results.json').read_text())
    original=json.loads((BASE/'wavefront_test/original/results.json').read_text())
    modified=json.loads((BASE/'wavefront_test/repaired/results.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,site in zip(axes,repairs['sites']):
        baseline=next(c for c in site['comparisons'] if c['proposal']=='baseline')
        best=next(c for c in site['comparisons'] if c['proposal']==site['selected_proposal'])
        x=np.arange(2);w=.35
        ax.bar(x-w/2,[baseline['target_error_by_hand'][h] for h in ['1','-1']],w,label='Original geometry',color='#94a3b8')
        ax.bar(x+w/2,[best['target_error_by_hand'][h] for h in ['1','-1']],w,label='Selected geometry',color='#2563eb')
        ax.set(xticks=x,xticklabels=['R-target input','L-target input'],ylabel='Squared complex-field error to target',title=site['site'])
        ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Local Maxwell comparison: lower target error is better; not whole-lens efficiency')
    fig.savefig(OUT/'local_repair_comparison.png',dpi=160)
    lines=['# Prototype pipeline through stage 3','',
           '1. Spatial audit: ten nearest-neighbor pairs from the existing lens were simulated in FDTDX with a 12.5 nm mesh. Outer-aperture, middle and central samples include smooth and high-contrast neighborhoods.','',
           f"Numerical screening resolved {audit['usable_count']}/{audit['total_cases']} sites. Among resolved samples, median absolute cross-phase discrepancy is {audit['median_abs_phase_difference_deg']:.2f}° and maximum is {audit['max_abs_phase_difference_deg']:.2f}°. Median absolute normal-order cross-power discrepancy is {audit['median_abs_power_difference_pp']:.2f} percentage points; maximum is {audit['max_abs_power_difference_pp']:.2f} percentage points. These are deliberately selected samples, not an aperture-wide average.",'',
           '2. Local correction: independent-cell smoothing candidates were generated but did not change the strongest phase-error site. Direct replacements were tested at one strong phase-error site and one strong cross-power-loss site. Selection requires energy-valid results for both circular inputs, lower mean squared error to the actual complex-field targets, and no worsening of either input beyond numerical tolerance.','',
           '| Site | Selected trial | Original joint target error | Selected joint target error | Adopted? |',
           '|---|---|---:|---:|---|']
    for s in repairs['sites']:
        b=next(c for c in s['comparisons'] if c['proposal']=='baseline');v=next(c for c in s['comparisons'] if c['proposal']==s['selected_proposal'])
        lines.append(f"| {s['site']} | {s['selected_proposal']} | {b['joint_target_error']:.5f} | {v['joint_target_error']:.5f} | {s['improves_both_input_average']} |")
    lines+=['',f"The exported draft contains {layout['pillar_count']:,} pillars and {layout['changed_pillars']} local geometry changes. It preserves the prior full layout separately. Tests support these periodic-pair changes, not full 2D neighborhoods or all similar geometry transitions.",'',
            '3. Forward wavefront tests: the original and modified layouts were propagated using their local Jones coefficients plus scalar Fresnel diffraction at z=470 µm. Both target channels were tested with x tilts ±0.5°/±1°, y tilts ±1°, and optical-path curvature radii ±4/±8/±16/±32 mm.','',
            '| Layout | Largest tilt-tracking residual | Curvature probes with two dominant peaks |',
            '|---|---:|---:|',
            f"| Original | {original['max_tilt_shift_error_um']:.4f} µm | {original['curvature_cases_with_two_lobes']}/16 |",
            f"| Modified draft | {modified['max_tilt_shift_error_um']:.4f} µm | {modified['curvature_cases_with_two_lobes']}/16 |",'',
            '| Channel, modified draft | Shift for +1° x tilt | Rotation for R=−8 mm | Rotation for R=+8 mm |',
            '|---|---:|---:|---:|']
    for ch in ['LCP','RCP']:
        rows={r['name']:r for r in modified['cases'] if r['channel']==ch}
        lines.append(f"| {ch} | {rows['tilt_x_1']['shift_um'][0]:.3f} µm | {rows['curvature_R_-8mm']['rotation_from_flat_deg']:+.2f}° | {rows['curvature_R_8mm']['rotation_from_flat_deg']:+.2f}° |")
    lines+=['','Interpretation: input tilt moves the pattern midpoint; input curvature rotates its two-lobe axis. These are forward-model calibration signals. The residual is a numerical peak-tracking error relative to f·sin(tilt), not a demonstrated sensor resolution.','',
            f"Unfiltered continuous-plane intensities include co-polarization leakage. The modified layout retains two dominant peaks in {modified['unfiltered_curvature_cases_with_two_lobes']}/16 curvature probes; its largest tilt-tracking residual is {modified['unfiltered_max_tilt_shift_error_um']:.4f} µm. This is not a camera-pixel or noise test.",'',
            'Validation: incident reference/Fresnel check, modal field-power/Poynting consistency, integration-window repeats where needed, both-input local target comparison, unchanged aperture/count/bounds, FFT Parseval, and predicted tilt shift.','',
            'Remaining limits: assumed lossless material indices; rotated-cell staircasing; finite mesh and integration accuracy; sparse periodic pair tests; the 110×260 nm / 10 nm library entry excluded from the spatial audit; normal-incidence pillar coefficients used in tilted-wavefront probes. Other geometry transitions remain uncorrected. No full-lens Maxwell solve, camera-pixel integration, noise test or decoder has been performed. The earlier ≈60% Jones/Fresnel focusing efficiency is not validated or corrected by this work.','',
            'Files: neighbor_audit/REPORT.md; local_repairs/fdtd/results.json; repaired_layout/pillar_layout.csv; wavefront_test/repaired/wavefront_psfs.png; wavefront_test/repaired/calibration_curves.png.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(audit_resolved=audit['usable_count'],changed_pillars=layout['changed_pillars'],modified_tilt_error_um=modified['max_tilt_shift_error_um']),indent=2))

if __name__=='__main__':main()
