from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rank_candidates import paired_results

BASE=Path(__file__).parent
baseline=json.loads((BASE/'summary.json').read_text())['sample_groups'][1]
ranked=paired_results(BASE/'search_round2')
direct=[]
duration_checks=[]
for name in ['direct_circular','fine_circular']:
    cfg=json.loads((BASE/name/'config.json').read_text())
    for r in json.loads((BASE/name/'results.json').read_text()):
        if r['kind']=='bare':continue
        r.update(duration_fs=cfg['duration_fs'],source_folder=str(BASE/name),
                 accepted=bool(abs(r['energy_balance']-1)<.005 and 0<=r['circular_cross_power']<=1))
        r['duration_stable']=None
        direct.append(r)
for name in ['duration_validation','fine_duration_validation']:
    path=BASE/f'{name}.json'
    check=json.loads(path.read_text())
    duration_checks.append(check)
    for r in direct:
        if (r['width_x_nm'],r['width_y_nm'],r['grid_nm']) == (check['width_x_nm'],check['width_y_nm'],check['grid_nm']):
            long_path=BASE/f'{name}.npz'
            if not long_path.exists():
                long_path=BASE/'long_duration_candidate.npz'
            long_trans=np.load(long_path)['transmitted']
            bare_trans=np.load(Path(r['source_folder'])/f"bare_0_0_dx{r['grid_nm']:g}.npz")['transmitted']
            t=complex(long_trans[0,0,0].mean()/bare_trans[0,0,0].mean())
            r.update(circular_cross_power=check['long_cross_power'],
                     circular_co_power=check['transmission']-check['long_cross_power'],
                     transmission=check['transmission'],reflection=check['reflection'],
                     energy_balance=check['energy_balance'],duration_fs=check['long_duration_fs'],
                     final_max_e=check['final_max_e'],duration_stable=check['passes_duration'],
                     phase_relative_bare_deg=float(np.angle(t,deg=True)),
                     amplitude_relative_bare=abs(t),runtime_s=check['runtime_s'],
                     long_run_phasor_file=str(long_path),
                     accepted=bool(check['passes_energy'] and check['passes_duration']))
accepted=[r for r in direct if r['accepted']]
assert accepted, 'No direct-source candidates passed energy balance.'
best=max(accepted,key=lambda r:r['circular_cross_power'])
ideal=json.loads((BASE/'ideal_dhpsf'/'results.json').read_text())
for r,target in zip(ideal,[7.9,15.4]):
    assert abs(r['main_lobe_separation_um']-target)<.2
    assert .79<r['phase_only_energy_fraction']<.84
summary=dict(baseline_cross_power=baseline['circular_cross_power'],
             best_direct=best,
             improvement_percentage_points=100*(best['circular_cross_power']-baseline['circular_cross_power']),
             direct_candidates=direct,linear_search_candidates=ranked,
             duration_checks=duration_checks,
             ideal_dhpsf=ideal,
             limitations=['Assumed lossless film indices, normal incidence, one periodic unit cell.',
                          'Local finite candidate search; not a proven global optimum.',
                          '110x260 at 10 nm is a nearby design, not a same-geometry mesh convergence test.',
                          'No full physical lens, decoder, fabrication layout, or phase-coverage library yet.'])
(BASE/'continuation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
plt.rcParams.update({'font.size':11})
fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for length,color in [(225,'#d97706'),(262.5,'#2563eb'),(250,'#16a34a')]:
    rs=sorted([r for r in ranked if r['length_nm']==length],key=lambda r:r['width_nm'])
    good=[r for r in rs if r['passes_energy']]
    bad=[r for r in rs if not r['passes_energy']]
    if good:axs[0].plot([r['width_nm'] for r in good],[100*r['cross_power'] for r in good],'o-',color=color,label=f'Length {length:g} nm')
    if bad:axs[0].scatter([r['width_nm'] for r in bad],[100*r['cross_power'] for r in bad],marker='x',s=70,color='#dc2626')
axs[0].set(xlabel='Pillar width (nm)',ylabel='Converted incident power (%)',title='Candidate search: estimates from x/y runs',ylim=(0,100))
axs[0].legend(fontsize=10);axs[0].grid(alpha=.2)
axs[0].text(.02,.02,'Red crosses: short-run energy check failed',transform=axs[0].transAxes,color='#b91c1c',fontsize=9)
labels=['75 × 250\nPrevious estimate']+[f"{r['width_x_nm']:g} × {r['width_y_nm']:g}\nGrid {r['grid_nm']:g} nm" for r in direct]
vals=[baseline['circular_cross_power']]+[r['circular_cross_power'] for r in direct]
bars=axs[1].bar(labels,np.array(vals)*100,color=['#94a3b8']+['#2563eb' if r['accepted'] else '#dc2626' for r in direct])
for bar,v in zip(bars,vals):
    axs[1].text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f'{100*v:.1f}%',ha='center',fontsize=11)
axs[1].set(ylabel='Converted incident power (%)',title='Direct circular-source validation\nRed: duration check not yet passed',ylim=(0,105))
axs[1].tick_params(axis='x',labelsize=9);axs[1].grid(axis='y',alpha=.2);axs[1].set_axisbelow(True)
fig.suptitle('SiNₓ unit-cell search: 532 nm, height 1000 nm, pitch 350 nm\nAssumed n(SiNₓ)=2.00, n(silica)=1.46; lossless',fontsize=14)
fig.savefig(BASE/'optimization_progress.png',dpi=160)
report=['# Continued metasurface simulations',
        '', '## Outcome',
        f"Best directly checked candidate among these runs: {best['width_x_nm']:g} x {best['width_y_nm']:g} nm.",
        f"Converted circular-polarization incident power: {best['circular_cross_power']*100:.3f}%.",
        f"Total transmission: {best['transmission']*100:.3f}%; reflection: {best['reflection']*100:.3f}%.",
        f"Energy-balance deviation: {abs(best['energy_balance']-1)*100:.4f}%.",
        '', '## Direct circular-source validation',
        'The two incident linear components use equal amplitude and a pi/2 source-phase difference. The measured incident Jones vector is checked for circularity. Output co/cross powers are found by projection onto the input polarization basis and its orthogonal circular basis, with total transmitted Poynting flux used for power normalization.',
        '', '| Width x length (nm) | Grid (nm) | Duration (fs) | Cross (%) | Co (%) | T+R | Accepted |',
        '|---|---:|---:|---:|---:|---:|---|']
for r in direct:
    report.append(f"| {r['width_x_nm']:g} x {r['width_y_nm']:g} | {r['grid_nm']:g} | {r['duration_fs']:g} | {r['circular_cross_power']*100:.3f} | {r['circular_co_power']*100:.3f} | {r['energy_balance']:.6f} | {r['accepted']} |")
report += ['', '## Duration checks',
           'Acceptance requires energy-balance error below 0.5%, and (when a longer run is available) converted-power drift below 0.5 percentage points. A short-run high-efficiency estimate is not enough.']
for c in duration_checks:
    report.append(f"- {c['width_x_nm']:g} x {c['width_y_nm']:g} nm: {c['short_duration_fs']:g} to {c['long_duration_fs']:g} fs; converted power changed by {c['change_percentage_points']:.3f} percentage points. Energy pass={c['passes_energy']}; duration pass={c['passes_duration']}.")
report += ['', '## Ideal phase-mask reference',
           'Independent scalar Fourier propagation using the published vortex-phase model and a clear circular pupil, with radius 40 um and focal length 470 um.',
           'Main lobes are connected regions above 5% of the global intensity peak. Their separation uses geometric centroids. Energy fraction is an ideal phase-only quantity and excludes nanopillar losses.',
           'Target phase arrays are saved as ideal_dhpsf/LCP_target_phase.npz and RCP_target_phase.npz.']
for r in ideal:
    report.append(f"- {r['channel']}: {r['main_lobe_separation_um']:.3f} um separation; {r['phase_only_energy_fraction']*100:.3f}% main-lobe energy.")
report += ['', '## Limits and next step']+['- '+s for s in summary['limitations']]
report += ['- High conversion at one geometry does not provide all propagation phases needed for the dual-channel lens. Next work must measure phase coverage while maintaining useful conversion, then map both target phase masks onto the resulting structures.',
           '', 'Sources: https://www.nature.com/articles/s41467-026-72887-7 and the downloaded Supplementary Note 1 in ../supplementary.pdf.']
(BASE/'CONTINUATION_REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
print(json.dumps(summary,indent=2))
