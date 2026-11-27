"""Approved 8-core temporal convergence diagnostic; preserves chip/library."""
from pathlib import Path
import json
import shutil
import numpy as np
import material_index_sweep as sweep

B = Path(__file__).parent
OUT = B / 'material_time_20261015'
TAG = 'n2.2_100x225'

def main():
    import psutil
    from run_unitcell import flux
    OUT.mkdir(exist_ok=True)
    assert len(psutil.Process().cpu_affinity()) == 8
    criteria = dict(power_change_max=.005, phase_change_max_deg=2., energy_error_max=.005, legacy_absolute_tail_max=.02)
    (OUT/'MANIFEST.json').write_text(json.dumps(dict(criteria=criteria, durations_fs=[1600,3200,6400],
        time_origin='Total FDTDX simulation time, not time after source ends',
        grid_nm=12.5, n=2.2, shape_nm=[100,225], cores=8,
        allowed_cpu_ids=psutil.Process().cpu_affinity(), reference='Validated 80 fs bare and homogeneous runs from material_index_20261015/long800'),indent=2))
    old = B/'material_index_20261015'
    rows = [json.loads((old/folder/(TAG+'.json')).read_text()) for folder in ['screen400','long800']]
    sweep.OUT = OUT
    verification=[]
    for duration in [1600,3200,6400]:
        folder=OUT/f'time{duration}';folder.mkdir(exist_ok=True)
        for name in ['reference.npz','reference_validation.json']:
            if not (folder/name).exists():shutil.copy2(old/'long800'/name,folder/name)
        row=sweep.stage(f'time{duration}',12.5,duration,[(2.2,100.,225.)])[0]
        # Independently re-extract saved phasors rather than trusting recorded metrics.
        ref=np.load(folder/'reference.npz');raw=np.load(folder/(TAG+'.npz'))
        t=flux(raw['transmitted'])/float(ref['incident_flux'])
        r=-flux(raw['upstream']-ref['upstream'])/float(ref['incident_flux'])
        tx,ty=raw['transmitted'][0,0,:2].mean(axis=(1,2,3))/ref['bare_e']
        cross_fraction=abs(tx-ty)**2/(abs(tx-ty)**2+abs(tx+ty)**2)
        computed=dict(transmission=t,reflection=r,cross_power=t*cross_fraction,
            co_power=t*(1-cross_fraction),retardance_deg=float(np.angle(tx/ty,deg=True)))
        errors={key:float(abs(value-row[key])) for key,value in computed.items()}
        assert max(errors.values())<1e-5, errors
        verification.append(dict(duration_fs=duration,absolute_errors=errors))
        rows.append(row)
    a,b=rows[-2:]
    delta=max(abs(a[k]-b[k]) for k in ['transmission','cross_power','co_power'])
    phase=abs((a['converted_phase_deg']-b['converted_phase_deg']+180)%360-180)
    stable=delta<criteria['power_change_max'] and phase<criteria['phase_change_max_deg']
    energy=all(r['energy_error']<criteria['energy_error_max'] for r in [a,b])
    tail=all(r['final_max_e']<criteria['legacy_absolute_tail_max'] for r in [a,b])
    result=dict(rows=rows,criteria=criteria,last_pair=dict(max_power_change=delta,phase_change_deg=phase,
        target_frequency_stable=stable,energy_gate=energy,legacy_tail_gate=tail,
        all_gates_pass=stable and energy and tail),verification=verification,
        limitations=['Time convergence at one grid does not establish mesh convergence.',
          'Raw values above unity are numerical overshoot, not physical efficiency.',
          'Meep comparison has different propagation direction and after-source time origin.',
          'Absolute final-field maximum is not Meep normalized probe squared-field decay.',
          'Assumed constant n=2.2 is not a measured film index; no existing chip/library changed.'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    times=[r['duration_fs']/1000 for r in rows]
    for key,label in [('transmission','Total transmission'),('cross_power','Converted power')]:
        axs[0,0].plot(times,[100*r[key] for r in rows],'o-',label=label)
    axs[0,0].axhline(100,color='k',ls=':');axs[0,0].set(ylabel='Incident-normalized power (%)');axs[0,0].legend()
    axs[0,1].plot(times,[100*r['energy_balance'] for r in rows],'o-')
    axs[0,1].axhspan(99.5,100.5,alpha=.15,color='green');axs[0,1].set(ylabel='T + R (%)')
    axs[1,0].plot(times,[r['converted_phase_deg'] for r in rows],'o-');axs[1,0].set(ylabel='Converted phase (deg)')
    axs[1,1].plot(times,[r['final_max_e'] for r in rows],'o-');axs[1,1].axhline(.02,color='k',ls=':');axs[1,1].set(ylabel='Final global max |E| (source units)')
    for ax in axs.flat:ax.set(xlabel='Total simulation time (ps)');ax.grid(alpha=.2)
    fig.suptitle('FDTDX duration test: n=2.2, 100 x 225 nm, grid 12.5 nm / 8 CPU cores')
    fig.savefig(OUT/'duration_convergence.png',dpi=160);plt.close(fig)
    lines=['# Temporal convergence diagnostic','', 'Durations are total FDTDX time, not time after source ends.','',
        '| Total ps | Cross (%) | T + R (%) | Converted phase (deg) | Final max E |','|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f'| {r["duration_fs"]/1000:g} | {100*r["cross_power"]:.5f} | {100*r["energy_balance"]:.5f} | {r["converted_phase_deg"]:.5f} | {r["final_max_e"]:.6f} |')
    lines+=['',json.dumps(result['last_pair'],indent=2),'',*result['limitations']]
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print('DURATION_COMPLETE '+json.dumps(result['last_pair']),flush=True)

if __name__=='__main__':main()
