"""Separate polarization conversion evidence from unresolved convergence gates."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from material_index_sweep import OUT

def main():
    result=json.loads((OUT/'results.json').read_text())
    rows=[]
    for r in result['selected_checks']:
        f=r['fine'];causes=[]
        if not r['temporal']['passed']:causes.append('coarse temporal/settling gate')
        if not r['mesh']['passed']:causes.append('coarse-to-fine gate')
        rows.append(dict(n=r['n'],width_nm=r['width_nm'],length_nm=r['length_nm'],
            fine_converted_incident_percent=100*f['cross_power'],fine_converted_transmitted_percent=100*f['converted_fraction_of_transmitted'],
            fine_retardance_deg=f['retardance_deg'],fine_energy_closure_error_percent=100*f['energy_error'],
            fine_end_field=f['final_max_e'],strictly_qualified=r['accepted_for_unitcell_comparison'],
            coarse_400_to_800_power_change_pp=100*r['temporal']['max_power_change'],
            coarse_400_to_800_phase_change_deg=r['temporal']['converted_phase_change_deg'],
            coarse_to_fine_power_change_pp=100*r['mesh']['max_power_change'],
            coarse_to_fine_phase_change_deg=r['mesh']['converted_phase_change_deg'],unresolved_gates=causes))
    summary=dict(status='FINITE_SCREENS_PASSED' if all(r['strictly_qualified'] for r in rows) else 'PROVISIONAL_WITH_CONVERGENCE_FLAGS',
        cases=rows,conclusion='Compare the controlled n change and retardance; do not identify the paper film index or replace the chip library from a single high-conversion post.',
        raw_incident_power_overshoot_note='A raw percentage above 100 is numerical error, not physical gain. Values are not clipped to hide it.')
    (OUT/'INTERPRETATION.json').write_text(json.dumps(summary,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained');x=np.arange(len(rows))
    labels=[f'n={r["n"]:g}\n{r["width_nm"]:g} x {r["length_nm"]:g} nm' for r in rows]
    values=[r['fine_converted_incident_percent'] for r in rows]
    axes[0].bar(x,values,color=['#8a9aaa','#2878cf','#1c9b83'])
    for xx,v in zip(x,values):axes[0].text(xx,v+.7,f'{v:.2f}%',ha='center')
    axes[0].set(xticks=x,xticklabels=labels,ylabel='Converted power / incident (%)',ylim=[0,max(105,max(values)+4)],title='Fine-grid estimates: 6.25 nm, 400 fs')
    axes[1].bar(x,[abs(r['fine_retardance_deg']) for r in rows],color=['#8a9aaa','#2878cf','#1c9b83'])
    axes[1].axhline(180,color='k',linestyle=':');axes[1].set(xticks=x,xticklabels=labels,ylabel='Absolute wrapped retardance (deg)',ylim=[0,190],title='Half-wave condition: 180 deg')
    fig.suptitle(summary['status']+'\nSelected geometry differs between indices; fixed-geometry sweep is in REPORT.md',fontsize=11)
    fig.savefig(OUT/'fine_index_comparison.png',dpi=160);plt.close(fig)
    lines=['# Interpretation of the material-index test','',summary['status'],'',
        '| n | Shape (nm) | Fine converted / incident (%) | Converted / transmitted (%) | Retardance (deg) | Energy error (%) | Strict gates passed |',
        '|---:|---|---:|---:|---:|---:|---|']
    for r in rows:lines.append(f'| {r["n"]:g} | {r["width_nm"]:g} x {r["length_nm"]:g} | {r["fine_converted_incident_percent"]:.3f} | {r["fine_converted_transmitted_percent"]:.3f} | {r["fine_retardance_deg"]:.3f} | {r["fine_energy_closure_error_percent"]:.4f} | {r["strictly_qualified"]} |')
    lines+=['','- The six-case screen holds each geometry fixed across n=2.0/2.1/2.2. These selected fine-grid cases use the best screened shape per higher index, so the selected-case graph changes both material and geometry.',
            '- The strict tail gate uses an absolute maximum final E-field of 0.02; a failing tail flag is recorded separately from changes in the target-wavelength phasor power and phase.',
            '- A high converted fraction of transmitted light indicates polarization conversion purity; it does not establish incident-normalized efficiency, temporal convergence or complete joint phase coverage.',
            '- These are constant, lossless hypothetical material indices. No measured film dispersion or extinction coefficient is supplied.',
            '- Original n=2 pupil and chip results remain unchanged.', '',summary['raw_incident_power_overshoot_note'],'',summary['conclusion']]
    lines.insert(-4,'- For one uniform deposited film, recompute the full library at the chosen common n. Do not append n=2.1/2.2 posts to the existing n=2 library and interpret the mixture as a single-material chip.')
    (OUT/'INTERPRETATION.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
