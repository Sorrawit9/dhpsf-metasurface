"""Spatial summary with numerical-quality flags, not lens-efficiency correction."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

OUT=Path(__file__).parent/'neighbor_audit'
def main():
    result=json.loads((OUT/'results.json').read_text())
    rows=result['cases'];history=json.loads((OUT/'histories.json').read_text())
    unresolved=set(result['unresolved'])
    usable=[r for r in rows if r['passes_energy'] and r['name'] not in unresolved]
    assert len(rows)==10 and len({r['name'] for r in rows})==10
    assert all(abs(r['field_power_vs_flux_error'])<.005 for r in usable)
    summary=dict(total_cases=len(rows),energy_pass_count=sum(r['passes_energy'] for r in rows),
                 usable_count=len(usable),unresolved=list(unresolved),
                 median_abs_phase_difference_deg=float(np.median([abs(r['phase_difference_deg']) for r in usable])) if usable else None,
                 max_abs_phase_difference_deg=max([abs(r['phase_difference_deg']) for r in usable],default=None),
                 median_abs_power_difference_pp=float(np.median([abs(r['power_difference_pp']) for r in usable])) if usable else None,
                 max_abs_power_difference_pp=max([abs(r['power_difference_pp']) for r in usable],default=None))
    colors=['#dc2626' if r['name'] in unresolved else '#2563eb' for r in rows]
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    axes[0].add_patch(Circle((0,0),40,fill=False,color='gray',lw=1))
    axes[0].scatter([r['x_um'] for r in rows],[r['y_um'] for r in rows],c=colors,s=50)
    for i,r in enumerate(rows):axes[0].annotate(str(i+1),(r['x_um'],r['y_um']),xytext=(5,5),textcoords='offset points')
    axes[0].set(xlim=(-44,44),ylim=(-44,44),aspect='equal',xlabel='Lens x (µm)',ylabel='Lens y (µm)',title='Ten selected nearest-neighbor pairs')
    ids=np.arange(1,len(rows)+1)
    for ax,key,title,unit in [(axes[1],'phase_difference_deg','Cross phase: FDTDX minus Jones','Difference (degrees)'),
                               (axes[2],'power_difference_pp','Cross power in normal diffraction order','Difference (percentage points)')]:
        ax.bar(ids,[r[key] for r in rows],color=colors)
        ax.axhline(0,color='gray',lw=.8);ax.set(xticks=ids,xlabel='Pair number',ylabel=unit,title=title);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Periodic-pair audit: blue = numerical screening passed; red = unresolved; excludes 110 × 260 nm')
    fig.savefig(OUT/'spatial_audit.png',dpi=150)
    lines=['# Spatial nearest-neighbor audit','',
           'Ten selected pairs from a radius-40 µm simulated lens layout. Each pair is periodically repeated in a 700×350 nm FDTDX domain; vertical pairs are rotated together into the same domain. 12.5 nm grid, 532 nm light, one circular input, assumed lossless SiNx n=2 and silica n=1.46. Both scalar focusing predictions and original per-pillar geometry files are unchanged.','',
           'The compared signal is the normal transmitted diffraction order. It is not main-lobe focusing efficiency. Selected cases include near-central, middle and outer-aperture locations, using nearest eligible neighbors or high-contrast neighbors within 3 µm of specified target locations. These deliberate samples are not a random or aperture-weighted survey.','',
           '| # | Site | Position µm | Shapes nm | Duration fs | Phase difference | Cross power difference | Energy error | Status |',
           '|---:|---|---|---|---:|---:|---:|---:|---|']
    for i,r in enumerate(rows):
        shape=', '.join(f"{p['width_nm']:g}×{p['length_nm']:g}" for p in r['pillars'])
        status='unresolved' if r['name'] in unresolved else 'numerical screening passed'
        lines.append(f"| {i+1} | {r['name']} | {r['x_um']:.2f}, {r['y_um']:.2f} | {shape} | {r['duration_fs']} | {r['phase_difference_deg']:+.2f}° | {r['power_difference_pp']:+.2f} pp | {100*(r['energy_balance']-1):+.3f}% | {status} |")
    lines+=['','Numerical checks: homogeneous-pulse incident reference and bare-interface Fresnel transmission; |T+R−1|<0.5%; low last-field magnitude (<0.02) or two energy-valid windows with phase drift <1° and cross-power drift <0.5 percentage points. Normal-order electric-field power agrees with Poynting flux within 0.5 percentage points. Rasters of unrotated odd/even-cell geometries were checked against the original library code. Screening is not proof of asymptotic phase convergence.','',
            'Longer integrations are recorded in histories.json. Where a repeat exists, its change is reported below; initial-only cases have no duration-convergence test.','']
    for r in rows:
        h=history[r['name']]
        if len(h)>1:
            phase=float(np.angle(complex(h[-1]['measured_c_real'],h[-1]['measured_c_imag'])/complex(h[-2]['measured_c_real'],h[-2]['measured_c_imag']),deg=True))
            power=100*(h[-1]['measured_cross_power']-h[-2]['measured_cross_power'])
            lines.append(f"- {r['name']}: {h[-2]['duration_fs']}→{h[-1]['duration_fs']} fs changed phase by {phase:+.3f}° and cross power by {power:+.3f} pp.")
    lines+=['','Limits:']+[f'- {s}' for s in result['limitations']]
    lines+=['','The earlier ≈60% whole-aperture main-lobe prediction is neither validated nor corrected by this sparse audit. If a location has substantial discrepancy, test a larger neighborhood and a finer rotated-geometry mesh before optimizing its geometry.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
