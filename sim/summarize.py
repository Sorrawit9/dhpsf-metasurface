import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).parent
rows=json.loads((ROOT/'results.json').read_text())
extra=json.loads((ROOT/'candidate'/'results.json').read_text())
refined=json.loads((ROOT/'refine10'/'results.json').read_text())
allrows=rows+extra+refined
fresnel=4*1.46/(1+1.46)**2
groups=[]
for folder,dx,shape in [(ROOT/'refine10',10,(100,200)),(ROOT/'candidate',12.5,(75,250))]:
    rs=json.loads((folder/'results.json').read_text())
    x=next(r for r in rs if (r['width_x_nm'],r['width_y_nm'])==shape)
    y=next(r for r in rs if (r['width_x_nm'],r['width_y_nm'])==shape[::-1])
    b=next(r for r in rs if r['kind']=='bare')
    def t(r): return r['amplitude_relative_bare']*np.exp(1j*np.deg2rad(r['phase_relative_bare_deg']))
    cx=b['transmission']*abs(t(x)-t(y))**2/4
    co=b['transmission']*abs(t(x)+t(y))**2/4
    delta=np.angle(t(y)/t(x),deg=True)
    groups.append(dict(width_x_nm=shape[0],width_y_nm=shape[1],grid_nm=dx,
                       transmission_x=x['transmission'],transmission_y=y['transmission'],
                       phase_x_relative_bare_deg=x['phase_relative_bare_deg'],
                       phase_y_relative_bare_deg=y['phase_relative_bare_deg'],
                       retardance_deg=float(delta),circular_cross_power=float(cx),
                       circular_co_power=float(co),
                       max_energy_error=max(abs(x['energy_balance']-1),abs(y['energy_balance']-1))))
checks={
    'bare_fresnel_expected_transmission':fresnel,
    'bare_fdtd_grid10_transmission':next(r['transmission'] for r in refined if r['kind']=='bare'),
    'duration_check': '100x200 and 200x100 compared at 80/240 fs; minor changes. Larger resonant cases not accepted at 240 fs.',
    'mesh_check':'25, 12.5, and 10 nm tested for 100x200; preliminary mesh sensitivity, not asymptotic convergence proof.',
    'sample_groups':groups,
    'rejected_short_runs':[r for r in rows if r['grid_nm']==12.5 and abs(r['energy_balance']-1)>.01],
}
(ROOT/'summary.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(2,2,figsize=(12,9),layout='constrained')
fig.suptitle('FDTDX: first nanopillar simulations at 532 nm\nAssumed lossless indices: SiNₓ 2.00 / silica 1.46',fontsize=17)
p=np.load(ROOT/'refine10'/'pillar_100_200_dx10.npz')['xz'][0,0,0,:,0,:]
up=np.load(ROOT/'refine10'/'bare_0_0_dx10.npz')['upstream'][0,0,0]
norm=abs(up.mean())
im=ax[0,0].imshow(abs(p)/norm,origin='lower',extent=(0,3.5,-175,175),aspect='auto',cmap='magma',vmin=0,vmax=3)
ax[0,0].add_patch(Rectangle((1.1,-55),1,100,fill=False,edgecolor='cyan',lw=1.6))
ax[0,0].axvline(1.1,color='white',ls=':',lw=1)
ax[0,0].set(xlabel='Propagation coordinate z (µm)',ylabel='x (nm)',title='100 × 200 nm pillar: harmonic field amplitude')
ax[0,0].text(1.6,120,'Pillar',color='white',ha='center')
fig.colorbar(im,ax=ax[0,0],label='|Ex| / bare upstream mean amplitude')
for shape,label,color in [((100,200),'x polarization','#2563eb'),((200,100),'y polarization (swapped geometry)','#d97706')]:
    selected=[r for r in rows+refined if (r['width_x_nm'],r['width_y_nm'])==shape]
    selected.sort(key=lambda r:r['grid_nm'],reverse=True)
    dx=[r['grid_nm'] for r in selected]
    ax[0,1].plot(dx,[r['phase_relative_bare_deg']%360 for r in selected],'o-',label=label,color=color)
    ax[1,0].plot(dx,[100*r['transmission'] for r in selected],'o-',label=label,color=color)
for a in (ax[0,1],ax[1,0]):
    a.set_xlabel('Grid spacing (nm)');a.invert_xaxis();a.grid(alpha=.2);a.legend(fontsize=9)
ax[0,1].set(ylabel='Phase relative to bare interface (deg)',title='Phase changes as the mesh is refined')
ax[1,0].set(ylabel='Transmitted incident power (%)',title='Principal-polarization transmission',ylim=(90,100))
labels=[f"{g['width_x_nm']} × {g['width_y_nm']} nm\nΔphase = {abs(g['retardance_deg']):.1f}°" for g in groups]
cross=np.array([g['circular_cross_power']*100 for g in groups]);co=np.array([g['circular_co_power']*100 for g in groups])
ax[1,1].bar(labels,cross,color='#2563eb',label='Converted circular polarization')
ax[1,1].bar(labels,co,bottom=cross,color='#cbd5e1',label='Same circular polarization')
for i,v in enumerate(cross):ax[1,1].text(i,v/2,f'{v:.1f}%',ha='center',va='center',color='white',weight='bold')
ax[1,1].set(ylabel='Fraction of incident power (%)',title='High transmission does not mean full conversion',ylim=(0,105))
ax[1,1].legend(fontsize=9,loc='upper center')
fig.savefig(ROOT/'simulation_results.png',dpi=160)
fig.savefig(ROOT/'simulation_results.svg')
report=['# Exploratory FDTDX nanopillar simulation','',
        'This is a periodic unit-cell calculation, not a DH-PSF lens or fabrication-qualified design.',
        'Incident wave travels from silica into air. Pillar height 1000 nm; pitch 350 nm; wavelength 532 nm.',
        'Lossless n(SiNx)=2.00 and n(silica)=1.46 are assumptions, not measured film optical constants.',
        'The input is x-linear polarization. A swapped unrotated geometry gives the other principal-axis response by symmetry.',
        'Transmission phase is referenced to the bare substrate at the identical output plane. Reflection is obtained by subtracting homogeneous-reference upstream complex fields.',
        '',f'Bare-interface analytic Fresnel T: {fresnel:.6f}; FDTD at 10 nm: {checks["bare_fdtd_grid10_transmission"]:.6f}.','',
        '| Width x × y (nm) | Grid (nm) | Tx | Ty | Retardance | Circular cross power | Max energy error |',
        '|---|---:|---:|---:|---:|---:|---:|']
for g in groups:
    report.append(f'| {g["width_x_nm"]} × {g["width_y_nm"]} | {g["grid_nm"]} | {g["transmission_x"]:.5f} | {g["transmission_y"]:.5f} | {g["retardance_deg"]:.2f} deg | {g["circular_cross_power"]:.5f} | {g["max_energy_error"]:.6f} |')
report += ['', '## Interpretation',
           '- Sample geometries transmit well, but do not meet the approximately 180-degree principal-axis retardance needed for efficient half-wave polarization conversion.',
           '- Circular powers are derived from the simulated principal-axis complex zeroth-order amplitudes. They have not been independently checked with a circularly polarized source.',
           '- Grid and duration sensitivity were checked, but no fully converged optimization was performed.',
           '- 250 × 150 and 200 × 200 nm samples failed the 240 fs energy-balance check; do not use those results as library entries.',
           '- Extending the 200 × 200 nm coarse-grid run to 1200 fs greatly changed T and reduced energy error, consistent with long-lived fields. More convergence work is required for these resonant samples.',
           '- A full dual-channel design needs a range of usable propagation phases, measured optical constants, rotation validation, and neighboring-cell validation.',
           '', '## Reproduction',
           'Run run_unitcell.py using the existing fdtdx-metalens virtual environment. CLI supports --grid, --duration, --shapes, and --output.',
           'Original sample: --grid 25 12.5 --duration 240 --all-shapes',
           'Refinement: --grid 10 --duration 160 --shapes 100x200 200x100 --output refine10',
           'Additional candidate: --grid 12.5 --duration 240 --shapes 75x250 250x75 --output candidate',
           'No existing solver files were modified.']
(ROOT/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
print(json.dumps(checks,indent=2))
