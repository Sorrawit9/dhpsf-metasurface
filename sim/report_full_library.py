"""Export the trial data without modifying any production design inputs."""
import csv,json,hashlib
import numpy as np

def report(out,manifest,entries):
    manifest=dict(manifest,matrix_order='Rows: output x,y; columns: input x,y.',
        circular_basis='plus=(1,+i)/sqrt(2), minus=(1,-i)/sqrt(2); no handedness label assigned.')
    (out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    entries=sorted(entries,key=lambda r:(r['width_nm'],r['length_nm']))
    accepted=[r for r in entries if r['accepted_for_trial']]
    phases=np.sort([r['phase_mod_pi_deg'] for r in accepted if r['cross_power_mean']>=.7])
    coverage=dict(min_cross_power_mean=.7,count=len(phases),
        largest_gap_mod_pi_deg=float(np.diff(np.r_[phases,phases[0]+180]).max()) if len(phases) else 180.)
    original=out.parent/'leakage_search_20261015/design/effective_chip_pupil.npz'
    original_hash=hashlib.sha256(original.read_bytes()).hexdigest()
    assert original_hash=='6e36d0506cc065e6063517bf202dc7ce1f12ddfcf71d59cf21a0b86b5bb15c19'
    validation=json.loads((out/'superposition_validation.json').read_text())
    corrected=manifest.get('material_layout')=='electric_yee_dual_average_v1'
    result=dict(status='COMPLETE_TRIAL',manifest=manifest,entries=entries,accepted_count=len(accepted),coverage=coverage,
        superposition_validation=validation,
        original_n2_chip_sha256=original_hash,
        limitations=['Nine sparse shapes do not establish complete joint-phase coverage.',
            'Only 100x225 has second-grid full-Jones validation; other shapes are single-grid trials.' if corrected else 'Trial acceptance is temporal/energy screening; full Jones matrices have no second-grid validation.',
            'Component-aligned material assignment passed representative symmetry tests; all four measured entries are retained.' if corrected else 'Off-diagonal simulator response is retained; its physical versus discretization origin is not isolated.',
            'Constant lossless n=2.2 is assumed, not measured.',
            'Residual-field decay is separate from target-frequency convergence.',
            'No neighbor, whole-chip or fabrication validation; old n=2 library and chip were not replaced.'])
    (out/'library_all.json').write_text(json.dumps(result,indent=2))
    (out/'library_usable_trial.json').write_text(json.dumps(dict(manifest=manifest,entries=accepted),indent=2))
    fields=['width_nm','length_nm','amplitude_x','phase_x_deg','amplitude_y','phase_y_deg',
        'transmission_x','transmission_y','reflection_x','reflection_y','cross_plus_to_minus','cross_minus_to_plus',
        'cross_power_mean','phase_mod_pi_deg','off_diagonal_power_max','max_axis_energy_error','accepted_for_trial','status']
    fields += [f'j{i}{j}_{part}' for i in range(2) for j in range(2) for part in ['real','imag']]
    rows=[]
    for entry in entries:
        row=dict(entry)
        for i in range(2):
            for j in range(2):
                for part in ['real','imag']:row[f'j{i}{j}_{part}']=entry[f'jones_{part}'][i][j]
        rows.append(row)
    with (out/'library.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    for ax,key,title,mult in zip(axs[:2],['cross_power_mean','phase_mod_pi_deg'],
        ['Mean converted incident power (%)','Converted phase modulo 180 (deg)'],[100,1]):
        arr=np.array([[next(r for r in entries if (r['width_nm'],r['length_nm'])==(w,l))[key]*mult
            for l in [200,225,250]] for w in [75,100,125]])
        im=ax.imshow(arr,origin='lower',aspect='auto',cmap='viridis');fig.colorbar(im,ax=ax)
        ax.set(xticks=[0,1,2],xticklabels=[200,225,250],yticks=[0,1,2],yticklabels=[75,100,125],xlabel='L (nm)',ylabel='W (nm)',title=title)
        for row in entries:
            x=[200,225,250].index(row['length_nm']);y=[75,100,125].index(row['width_nm'])
            ax.text(x,y,f'{row[key]*mult:.1f}'+(' *' if not row['accepted_for_trial'] else ''),ha='center',va='center',
                color='black' if im.norm(row[key]*mult)>.55 else 'white')
    for row in entries:
        axs[2].scatter(row['phase_x_deg'],row['phase_y_deg'],s=45+130*row['cross_power_mean'],
            marker='o' if row['accepted_for_trial'] else 'x',color='tab:blue' if row['accepted_for_trial'] else 'tab:red')
        axs[2].annotate(f'{row["width_nm"]}x{row["length_nm"]}',(row['phase_x_deg'],row['phase_y_deg']),
            xytext=(3,3),textcoords='offset points',fontsize=7)
    axs[2].set(xlabel='Jxx phase (deg)',ylabel='Jyy phase (deg)',title='Joint phase samples / red x: needs checks');axs[2].grid(alpha=.2)
    fig.suptitle('Full Jones trial library / assumed n=2.2 / 12.5 nm / 1.6 ps per input / * needs more validation')
    fig.savefig(out/'library_overview.png',dpi=160);plt.close(fig)
    lines=['# Nine-entry full Jones trial library','',f'Trial-usable entries: {len(accepted)} / 9.',
        'Two true linear input polarizations; no diagonal-only assumption.',
        f'Independent circular-input field prediction error: {validation["relative_mean_output_vector_error"]:.8g}.','',
        '| W x L nm | Mean converted % | Phase x deg | Phase y deg | Axis energy error % | Time check | Trial usable |',
        '|---|---:|---:|---:|---:|---|---|']
    for row in entries:lines.append(f'| {row["width_nm"]} x {row["length_nm"]} | {100*row["cross_power_mean"]:.3f} | {row["phase_x_deg"]:.3f} | {row["phase_y_deg"]:.3f} | {100*row["max_axis_energy_error"]:.3f} | {row["temporal_check"]["passed"]} | {row["accepted_for_trial"]} |')
    lines+=['',json.dumps(coverage,indent=2),'',*result['limitations']]
    (out/'REPORT.md').write_text('\n'.join(lines))
    (out/'STATUS.json').write_text(json.dumps(dict(status='COMPLETE_TRIAL',accepted_count=len(accepted),total_cases=9),indent=2))
    print('FULL_LIBRARY_COMPLETE '+json.dumps(dict(accepted_count=len(accepted),coverage=coverage)),flush=True)
