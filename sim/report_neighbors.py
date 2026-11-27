"""Render the completed supercell check without extrapolating to lens efficiency."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).parent/'neighbor_check'
parser=argparse.ArgumentParser();parser.add_argument('--duration',type=int,default=400)
args=parser.parse_args()
rows=json.loads((BASE/f'results_{args.duration}fs.json').read_text())
mixed=next(r for r in rows if r['scene']=='mixed')
control=next(r for r in rows if r['scene']=='uniform_control')
assert all(abs(r['field_power_vs_flux_error'])<.005 for r in rows), 'Modal power normalization needs investigation.'
assert control['passes_energy'], 'Uniform control has not passed energy closure.'
assert control['cross_complex_relative_error']<.03, 'Uniform supercell differs significantly from library.'
mask=np.load(BASE/f'mixed_{args.duration}fs.npz')['occupied']
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
axes[0].imshow(mask.T,origin='lower',extent=(0,700,0,700),cmap='Blues',vmin=0,vmax=1,interpolation='nearest')
axes[0].axvline(350,color='gray',lw=.7);axes[0].axhline(350,color='gray',lw=.7)
for p in mixed['pillars']:
    axes[0].text((p['cell_x']+.5)*350,(p['cell_y']+.5)*350+135,
                 f"{p['width_nm']:g} × {p['length_nm']:g} nm\nθ={np.rad2deg(p['theta_rad']):.1f}°",ha='center',va='center',fontsize=9,
                 bbox=dict(facecolor='white',alpha=.95,edgecolor='none',pad=1.5))
axes[0].set(title='Selected layout patch: periodic repetition',xlabel='x (nm)',ylabel='y (nm)')
x=np.arange(len(rows));width=.35
pred=[100*r['cross_zeroth_power_predicted'] for r in rows]
actual=[100*r['cross_zeroth_power_measured'] for r in rows]
axes[1].bar(x-width/2,pred,width,label='Independent-cell Jones prediction',color='#94a3b8')
axes[1].bar(x+width/2,actual,width,label='4-pillar FDTDX',color='#2563eb')
for i,r in enumerate(rows):
    axes[1].text(i,max(pred[i],actual[i])+1,f"Phase difference {r['cross_phase_difference_deg']:.2f}°",ha='center',fontsize=10)
axes[1].set(xticks=x,xticklabels=['Uniform control','Mixed layout patch'],ylabel='Incident power in cross-polarized zeroth order (%)',ylim=(0,max(pred+actual)+15),title='Normal transmitted diffraction order')
axes[1].legend(loc='lower left',fontsize=9);axes[1].grid(axis='y',alpha=.2)
fig.suptitle(f'Neighbor/rotation stress check: 12.5 nm grid, {args.duration} fs; not whole-lens efficiency')
fig.savefig(BASE/'neighbor_comparison.png',dpi=160)
lines=['# Periodic neighbor and rotation check','',
       'Two 700 × 700 nm periodic supercells containing four pillars were simulated in FDTDX. The uniform control contains four 75 × 250 nm pillars. The mixed patch was extracted from the generated lens near x=−14.7 µm, y=0, selected for strong contrast within a restricted nonresonant subset. Height=1000 nm, pitch=350 nm, wavelength=532 nm; assumed lossless n(SiNx)=2 and n(silica)=1.46.','',
       'Comparison uses the normal transmitted (zeroth diffraction) order and its complex cross-polarization coefficient. The Jones prediction is the coherent average of the four local cross coefficients with their rotations. Other orders are allowed by the enlarged periodicity; their power is not counted as normal-order conversion.','',
       '| Case | Jones cross power | FDTDX cross power | Phase difference | Total T | Other transmitted orders | T+R−1 |',
       '|---|---:|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append(f"| {r['scene']} | {100*r['cross_zeroth_power_predicted']:.3f}% | {100*r['cross_zeroth_power_measured']:.3f}% | {r['cross_phase_difference_deg']:.3f}° | {100*r['transmission']:.3f}% | {100*r['other_order_transmission']:.3f}% | {100*(r['energy_balance']-1):+.3f}% |")
lines+=['','Checks: unrotated odd/even geometry rasters exactly match the original unit-cell implementation; uniform-control energy closure and complex Jones response pass; electric-field modal power and normal-order Poynting flux agree within 0.5 percentage points.','',
        'Interpretation limits: the mixed discrepancy includes local interaction, pillar rotation on a Cartesian grid, and repeated-supercell diffraction. It does not isolate neighbor coupling alone, and cannot be converted directly into a corrected whole-lens efficiency. A periodic four-pillar patch also does not represent all neighborhoods of the 41,073-pillar lens. Finite-duration phase convergence and finer rotated-geometry meshes are not established by this test. The prior ≈60% main-lobe result remains a local Jones/Fresnel estimate.']
(BASE/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps([dict(scene=r['scene'],phase_difference_deg=r['cross_phase_difference_deg'],cross_power_prediction=r['cross_zeroth_power_predicted'],cross_power_fdtd=r['cross_zeroth_power_measured'],energy_pass=r['passes_energy'],final_max_e=r['final_max_e']) for r in rows],indent=2))
