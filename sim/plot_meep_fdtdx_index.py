"""Compare supplied Meep raw data with the controlled FDTDX n sweep.

Plots data already simulated. No supplied notebook code or FDTD is executed.
"""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

B=Path(__file__).parent;CHU=B.parent/'received_packages_20261015/Chu/metasurface_package'
ROOT=B/'material_index_20261015';OUT=ROOT/'meep_comparison'
BLUE='#2774b5';ORANGE='#e17a24';GREEN='#20846b'

def amplitude(record,ref):
    T=np.asarray(record['power'])/np.asarray(ref['power'])
    E=np.asarray(record['field_real'])+1j*np.asarray(record['field_imag'])
    E0=np.asarray(ref['field_real'])+1j*np.asarray(ref['field_imag'])
    return np.sqrt(T)*np.exp(1j*np.angle(E/E0)),T

def meep_pair(data,w,h,spectrum=False):
    source=data['runs'] if spectrum else data['pillars'];ref=data['runs']['air'] if spectrum else data['air']
    prefix='n2.20_' if spectrum else ''
    x=source[f'{prefix}{w}x{h}'];y=source[f'{prefix}{h}x{w}'];ax,tx=amplitude(x,ref);ay,ty=amplitude(y,ref)
    cp=100*abs(ax-ay)**2/4;co=100*abs(ax+ay)**2/4
    assert np.allclose(cp+co,50*(tx+ty)), 'Jones power identity'
    delta=np.angle(ax*np.conj(ay),deg=True)
    i=int(np.argmin(abs(1000/np.asarray(x['frequencies'])-532))) if spectrum else None
    get=lambda v:float(v[i] if spectrum else v)
    return dict(solver='Meep',n=2.2 if spectrum else data['parameters']['n_pillar'],width_nm=w,length_nm=h,
        grid_nm=1000/data['parameters']['resolution'],cross_percent=get(cp),retardance_deg=get(delta),
        time_converged=bool(x['time_converged'] and y['time_converged']),
        x_after_source_fs=x['after_source_time']*1e9/299792458,
        y_after_source_fs=y['after_source_time']*1e9/299792458,total_duration_fs=None,
        qualifier='Stored Meep stopping flag; not independently rerun')

def fdtdx_row(r,qualified=False):
    return dict(solver='FDTDX',n=r['n'],width_nm=r['width_nm'],length_nm=r['length_nm'],grid_nm=r['grid_nm'],
        cross_percent=100*r['cross_power'],retardance_deg=r['retardance_deg'],time_converged=None,
        strict_all_gates_passed=qualified,x_after_source_fs=None,y_after_source_fs=None,
        total_duration_fs=r['duration_fs'],energy_error_percent=100*r['energy_error'],final_max_e=r['final_max_e'],
        qualifier='Provisional: full settling/convergence gates not passed')

def label(row):return f'n={row["n"]:g}\n{row["width_nm"]:g} x {row["length_nm"]:g}'

def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    result=json.loads((ROOT/'results.json').read_text());assert result['status']=='COMPLETE'
    meep=[]
    for n in [2.,2.1,2.2]:
        p=CHU/('03_sweep_n2.0/results/metasurface_sweep_res80.json' if n==2 else f'04_sweep_n/results/metasurface_sweep_res80_n{n:.2f}.json')
        data=json.loads(p.read_text())
        for w,h in [(100,250),(100,225)]:meep.append(dict(meep_pair(data,w,h),source=str(p)))
    data=json.loads((CHU/'05_candidates/results/metasurface_candidates_res120.json').read_text())
    fine_meep=meep_pair(data,100,225,True)
    f400=[fdtdx_row(r) for r in result['screen']]
    paired=[]
    for m in meep:
        matches=[r for r in f400 if (r['n'],r['width_nm'],r['length_nm'])==(m['n'],m['width_nm'],m['length_nm'])]
        assert len(matches)==1;f=matches[0];assert m['grid_nm']==f['grid_nm']==12.5
        paired.append(dict(n=m['n'],width_nm=m['width_nm'],length_nm=m['length_nm'],meep=m,fdtdx=f,
            power_difference_pp=f['cross_percent']-m['cross_percent'],
            abs_retardance_difference_deg=abs(f['retardance_deg'])-abs(m['retardance_deg'])))
    fig,axes=plt.subplots(1,2,figsize=(14,6));fig.subplots_adjust(left=.065,right=.99,bottom=.24,top=.77,wspace=.25);x=np.arange(6);width=.36
    for ax,key,title,ylab in [(axes[0],'cross_percent','Converted incident power','Power / incident (%)'),
                              (axes[1],'retardance_deg','Principal-axis phase difference','Absolute wrapped phase difference (deg)')]:
        for offset,solver,color in [(-width/2,'meep',BLUE),(width/2,'fdtdx',ORANGE)]:
            values=[abs(p[solver][key]) for p in paired]
            bars=ax.bar(x+offset,values,width,color=color,alpha=.85,label='Meep' if solver=='meep' else 'FDTDX / 400 fs total')
            for bar,p,v in zip(bars,paired,values):
                unsettled=(solver=='fdtdx' or not p[solver]['time_converged'])
                if unsettled:bar.set_hatch('///');bar.set_alpha(.55)
                ax.annotate(f'{v:.1f}',(bar.get_x()+bar.get_width()/2,v),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
        target=100 if key=='cross_percent' else 180
        ax.axhline(target,color='#555555',linestyle=':',linewidth=1)
        ax.set(xticks=x,xticklabels=[label(p) for p in paired],ylabel=ylab,title=title,ylim=(0,target+10))
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(handles=[Patch(facecolor=BLUE,label='Meep / variable after-source duration'),
        Patch(facecolor=ORANGE,alpha=.55,hatch='///',label='FDTDX / 400 fs total'),
        Patch(facecolor='white',edgecolor='#777777',hatch='///',label='Stopping/convergence flags unresolved')],loc='lower left',fontsize=8)
    fig.suptitle('Meep vs FDTDX: matched n, geometry and 12.5 nm grid\n532 nm / 350 nm pitch / 1 um post height',fontsize=14,y=.98)
    fig.text(.02,.018,'Durations and illumination direction differ: Meep air -> glass; FDTDX glass -> air.\nHatching marks the stored Meep nonconvergence or FDTDX unresolved checks; values are raw estimates.',fontsize=9)
    fig.savefig(OUT/'matched_grid_comparison.png',dpi=165);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(13,5.5));fig.subplots_adjust(left=.06,right=.985,bottom=.23,top=.75,wspace=.3);selected=[]
    for ax,check in zip(axes,result['selected_checks']):
        n,w,h=check['n'],check['width_nm'],check['length_nm'];same=lambda r:(r['n'],r['width_nm'],r['length_nm'])==(n,w,h)
        m=next(r for r in meep if same(r));s=next(r for r in f400 if same(r));f=fdtdx_row(check['fine'],check['accepted_for_unitcell_comparison'])
        l=fdtdx_row(json.loads((ROOT/'long800'/f'n{n:g}_{w:g}x{h:g}.json').read_text()))
        ms=[m,fine_meep] if n==2.2 else [m]
        ax.plot([r['grid_nm'] for r in ms],[r['cross_percent'] for r in ms],color=BLUE,linewidth=1)
        for r in ms:ax.scatter(r['grid_nm'],r['cross_percent'],s=85,marker='o',facecolors=BLUE if r['time_converged'] else 'white',edgecolors=BLUE,zorder=4)
        ax.plot([s['grid_nm'],f['grid_nm']],[s['cross_percent'],f['cross_percent']],color=ORANGE,marker='s',markerfacecolor='white',markersize=8)
        ax.scatter(l['grid_nm'],l['cross_percent'],color=GREEN,marker='x',s=90,linewidths=2,zorder=5)
        allrows=ms+[s,l,f];low=min(r['cross_percent'] for r in allrows)-1;high=max(r['cross_percent'] for r in allrows)+1.5
        ax.set(xlim=(13,5.7),xticks=[12.5,8.333333333333,6.25],xticklabels=['12.5','8.33','6.25'],ylim=(low,high),
               xlabel='Grid spacing (nm)',ylabel='Converted power / incident (%)',title=f'n={n:g} / {w:g} x {h:g} nm')
        if high>100:
            ax.axhline(100,color='#b44',linestyle=':');ax.axhspan(100,high,color='#d66',alpha=.1)
        for r in [m,s,l,f]+([fine_meep] if n==2.2 else []):
            offset=(8 if r['solver']=='Meep' else (-14 if r['total_duration_fs']==400 else 6))
            ax.annotate(f'{r["cross_percent"]:.2f}',(r['grid_nm'],r['cross_percent']),xytext=(0,offset),textcoords='offset points',ha='center',fontsize=8)
        ax.grid(alpha=.2);selected.extend(allrows)
    fig.suptitle('Mesh and duration checks: raw values, not qualified efficiencies\nOpen markers = unresolved convergence; values above 100% are numerical overshoot',fontsize=12,y=.98)
    fig.legend(handles=[Line2D([0],[0],marker='o',color=BLUE,label='Meep / variable duration'),
        Line2D([0],[0],marker='s',markerfacecolor='white',color=ORANGE,label='FDTDX / 400 fs total'),
        Line2D([0],[0],marker='x',color=GREEN,linestyle='none',label='FDTDX / 800 fs total')],loc='lower center',ncol=3,fontsize=9)
    fig.savefig(OUT/'mesh_time_comparison.png',dpi=165);plt.close(fig)

    flat=[]
    for p in paired:flat.extend([p['meep'],p['fdtdx']])
    flat.extend([r for r in selected if not (r['solver']=='Meep' and r['grid_nm']==12.5) and not (r['solver']=='FDTDX' and r['grid_nm']==12.5 and r['total_duration_fs']==400)])
    fields=sorted(set(k for r in flat for k in r))
    with (OUT/'comparison_data.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(flat)
    findings=dict(matched_pairs=paired,meep_fine_n22=fine_meep,
        maximum_matched_grid_power_difference_pp=max(abs(p['power_difference_pp']) for p in paired),
        all_fdtdx_strictly_qualified=False,simulation_rerun=False)
    (OUT/'comparison.json').write_text(json.dumps(findings,indent=2))
    lines=['# Meep / FDTDX material-index comparison','',
        'Both plots use existing data; no new FDTD was run.','',
        '| n | Geometry (nm) | Meep 12.5 nm (%) | FDTDX 12.5 nm / 400 fs (%) | Difference (pp) | Meep settled |',
        '|---:|---|---:|---:|---:|---|']
    for p in paired:lines.append(f'| {p["n"]:g} | {p["width_nm"]:g} x {p["length_nm"]:g} | {p["meep"]["cross_percent"]:.3f} | {p["fdtdx"]["cross_percent"]:.3f} | {p["power_difference_pp"]:+.3f} | {p["meep"]["time_converged"]} |')
    lines+=['','- The matched-grid panel holds geometry and n fixed. Simulation duration, illumination direction, source pulse and solver implementation are not identical.',
        '- Meep uses linear-axis runs combined with power-normalized Jones amplitudes; FDTDX uses direct circular incidence with flux-normalized decomposition.',
        '- The supplied Meep flag is not a fresh convergence test. FDTDX cases have unresolved strict settling/energy/mesh criteria.',
        '- The grid panel uses 8.33 nm Meep and 6.25 nm FDTDX where available; these are not the same fine grid.',
        '- Raw FDTDX n=2.2 fine conversion 100.694% is numerical error and is deliberately not clipped.',
        '- Meep n=2.2 fine 100 x 225 nm uses approximately 4803 fs AFTER the pulse ends for the y-axis run; FDTDX fine uses 400 fs TOTAL.',
        '- Agreement of some raw scalar outputs does not establish solver equivalence or physical whole-chip efficiency.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    assert len(paired)==6 and np.isclose(fine_meep['cross_percent'],99.58040063395246)
    print(json.dumps({k:v for k,v in findings.items() if k!='matched_pairs'},indent=2))
    print('MATCHED GRID PAIRS')
    for p in paired:print(p['n'],p['width_nm'],p['length_nm'],round(p['meep']['cross_percent'],3),round(p['fdtdx']['cross_percent'],3),round(p['power_difference_pp'],3))

if __name__=='__main__':main()
