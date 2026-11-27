"""Controlled six-cell material-index screen plus temporal/fine-grid checks.

No existing library or chip layout is replaced. n is a hypothesis, not measured.
"""
from pathlib import Path
import json,time,gc
import numpy as np

B=Path(__file__).parent;OUT=B/'material_index_20261015'
CRITERIA=dict(energy_error_max=.005,tail_max=.02,temporal_power_change_max=.005,
              temporal_phase_change_max_deg=2.,mesh_power_change_max=.02,mesh_phase_change_max_deg=5.)

def replace_pillar_index(inv,n):
    inv=np.asarray(inv);mask=np.isclose(inv,.25,rtol=0,atol=1e-7)
    if not mask.any():raise ValueError('No baseline n=2 pillar material found')
    result=inv.copy();result[mask]=1/n**2;return result

def case_tag(n,w,h):return f'n{n:g}_{w:g}x{h:g}'

def stage(name,dx,duration,cases):
    import jax.numpy as jnp
    import psutil
    from loguru import logger
    from run_unitcell import build,flux
    logger.remove();folder=OUT/name;folder.mkdir(exist_ok=True,parents=True)
    todo=[c for c in cases if not (folder/(case_tag(*c)+'.json')).exists()]
    if not todo:return [json.loads((folder/(case_tag(*c)+'.json')).read_text()) for c in cases]
    assert len(psutil.Process().cpu_affinity())==8
    assert all(np.isclose(v/dx,round(v/dx)) for _,w,h in cases for v in [w,h])
    cfg=dict(grid_nm=dx,duration_fs=duration,normalization_duration_fs=80,
             wavelength_nm=532,pitch_nm=350,height_nm=1000,silica_n=1.46,source='circular, silica to air',
             material='Isotropic lossless SiNx; n varied only inside existing post voxels',cases=cases)
    (folder/'config.json').write_text(json.dumps(cfg,indent=2))
    reference=folder/'reference.npz'
    if reference.exists():
        r=np.load(reference);uniform=r['upstream'];be=r['bare_e'];sinc=float(r['incident_flux']);Tb=float(r['bare_T'])
    else:
        solve,eps,_,_=build(dx,80,'circular')
        u=tuple(np.asarray(v) for v in solve(eps('homogeneous')))
        bare=tuple(np.asarray(v) for v in solve(eps('bare')))
        uniform=u[0];sinc=flux(uniform);be=bare[1][0,0,:2].mean(axis=(1,2,3));Tb=flux(bare[1])/sinc
        Rb=-flux(bare[0]-uniform)/sinc
        assert abs(Tb+Rb-1)<.001 and float(u[3])<1e-4 and float(bare[3])<1e-4
        assert abs(Tb-4*1.46/(1+1.46)**2)<.002
        np.savez_compressed(reference,upstream=uniform,bare_e=be,incident_flux=sinc,bare_T=Tb)
        (folder/'reference_validation.json').write_text(json.dumps(dict(T=Tb,R=Rb,energy_balance=Tb+Rb,
            homogeneous_tail=float(u[3]),bare_tail=float(bare[3])),indent=2))
        del solve,eps,u,bare;gc.collect()
    solve,eps,_,_=build(dx,duration,'circular')
    for n,w,h in todo:
        tick=time.perf_counter();original=eps('pillar',w,h);inv=replace_pillar_index(original,n)
        up,tr,xz,tail=tuple(np.asarray(v) for v in solve(jnp.asarray(inv)))
        T=flux(tr)/sinc;R=-flux(up-uniform)/sinc;E=tr[0,0,:2].mean(axis=(1,2,3));tx,ty=E/be
        c=np.sqrt(Tb)*(tx-ty)/2;a=np.sqrt(Tb)*(tx+ty)/2
        raw=abs(c)**2+abs(a)**2;scale=np.sqrt(T/raw);c*=scale;a*=scale
        row=dict(n=n,width_nm=w,length_nm=h,grid_nm=dx,duration_fs=duration,
            transmission=T,reflection=R,energy_balance=T+R,energy_error=abs(T+R-1),
            cross_power=float(abs(c)**2),co_power=float(abs(a)**2),
            converted_fraction_of_transmitted=float(abs(c)**2/T),retardance_deg=float(np.angle(tx/ty,deg=True)),
            converted_phase_deg=float(np.angle(c,deg=True)),c_real=float(c.real),c_imag=float(c.imag),
            a_real=float(a.real),a_imag=float(a.imag),raw_scalar_norm=float(raw),flux_normalization_factor=float(scale),
            final_max_e=float(tail),runtime_s=time.perf_counter()-tick,
            post_voxel_count=int(np.isclose(np.asarray(original),.25,atol=1e-7,rtol=0).sum()))
        row['screen_pass']=bool(row['energy_error']<CRITERIA['energy_error_max'] and row['final_max_e']<CRITERIA['tail_max'])
        tag=case_tag(n,w,h);np.savez_compressed(folder/(tag+'.npz'),upstream=up,transmitted=tr,xz=xz)
        (folder/(tag+'.json')).write_text(json.dumps(row,indent=2))
        (OUT/'STATUS.json').write_text(json.dumps(dict(stage=name,latest=row),indent=2))
        print('MATERIAL_CELL '+name+' '+json.dumps(row),flush=True)
    del solve,eps;gc.collect()
    return [json.loads((folder/(case_tag(*c)+'.json')).read_text()) for c in cases]

def compare(a,b,power_limit,phase_limit):
    phase=abs((a['converted_phase_deg']-b['converted_phase_deg']+180)%360-180)
    power=max(abs(a[k]-b[k]) for k in ['cross_power','co_power','transmission'])
    return dict(max_power_change=power,converted_phase_change_deg=phase,
                passed=bool(a['screen_pass'] and b['screen_pass'] and power<power_limit and phase<phase_limit))

def main():
    import psutil
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    cpus=psutil.Process().cpu_affinity();assert len(cpus)==8
    (OUT/'cpu_runtime.json').write_text(json.dumps(dict(pid=psutil.Process().pid,allowed_cpu_ids=cpus),indent=2))
    manifest=dict(criteria=CRITERIA,indices=[2.,2.1,2.2],shapes_nm=[[100,250],[100,225]],
        stages='All six cells at 12.5 nm/400 fs; n=2 baseline 100x250 plus best screened shape per higher n at 12.5 nm/800 fs and 6.25 nm/400 fs.',
        original_design_preserved=True,measured_material_index=False)
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    cases=[(n,w,h) for n in [2.,2.1,2.2] for w,h in [(100.,250.),(100.,225.)]]
    screen=stage('screen400',12.5,400,cases)
    selected=[(2.,100.,250.)]
    for n in [2.1,2.2]:
        good=[r for r in screen if r['n']==n and r['screen_pass']]
        # Retain a candidate for diagnosis if neither settles; it cannot pass later gates silently.
        r=max(good or [r for r in screen if r['n']==n],key=lambda r:r['cross_power'])
        selected.append((n,r['width_nm'],r['length_nm']))
    (OUT/'selected.json').write_text(json.dumps(selected,indent=2))
    long=stage('long800',12.5,800,selected)
    fine=stage('fine400',6.25,400,selected)
    checked=[]
    for case in selected:
        key=lambda r:(r['n'],r['width_nm'],r['length_nm'])==case
        s=next(r for r in screen if key(r));l=next(r for r in long if key(r));f=next(r for r in fine if key(r))
        temporal=compare(s,l,.005,2.);mesh=compare(s,f,.02,5.)
        checked.append(dict(n=case[0],width_nm=case[1],length_nm=case[2],temporal=temporal,mesh=mesh,
                            accepted_for_unitcell_comparison=bool(temporal['passed'] and mesh['passed']),fine=f))
    result=dict(status='COMPLETE',screen=screen,selected_checks=checked,elapsed_seconds_this_invocation=time.perf_counter()-start,
        limitations=['Three lossless constant indices are hypotheses, not measurements of the paper film.',
                     'Two fixed geometries only; not a full geometry library or material optimization.',
                     'Fine grid has one 400 fs duration and an end-field screen, with temporal doubling checked on coarse grid only.',
                     'Circular source from silica into air; compare Meep only after matching direction, conventions and flux normalization.',
                     'Unit-cell conversion is not whole-chip useful-light efficiency; existing n=2 chip/library was not modified.'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for shape,label in [((100.,250.),'100 x 250 nm'),((100.,225.),'100 x 225 nm')]:
        rows=[r for r in screen if (r['width_nm'],r['length_nm'])==shape]
        axes[0].plot([r['n'] for r in rows],[100*r['cross_power'] for r in rows],'o-',label=label)
        axes[1].plot([r['n'] for r in rows],[abs(r['retardance_deg']) for r in rows],'o-',label=label)
    axes[0].set(xlabel='Assumed SiNx refractive index',ylabel='Converted power / incident (%)',title='Fixed geometry / 12.5 nm, 400 fs')
    axes[1].axhline(180,color='k',linestyle=':');axes[1].set(xlabel='Assumed SiNx refractive index',ylabel='Absolute wrapped retardance (deg)',title='Principal-axis phase difference')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Controlled material-index test / 532 nm / normal incidence / 8 CPU cores')
    fig.savefig(OUT/'index_comparison.png',dpi=160);plt.close(fig)
    lines=['# Controlled material-index test','',
        '| n | Shape (nm) | Converted incident power (%) | Co power (%) | Retardance (deg) | Screen pass |',
        '|---:|---|---:|---:|---:|---|']
    for r in screen:lines.append(f'| {r["n"]:g} | {r["width_nm"]:g} x {r["length_nm"]:g} | {100*r["cross_power"]:.3f} | {100*r["co_power"]:.3f} | {r["retardance_deg"]:.3f} | {r["screen_pass"]} |')
    lines+=['','## Selected validation','', '| n | Shape | Fine converted power (%) | Time check | Mesh check | Accepted |', '|---:|---|---:|---|---|---|']
    for r in checked:lines.append(f'| {r["n"]:g} | {r["width_nm"]:g} x {r["length_nm"]:g} | {100*r["fine"]["cross_power"]:.3f} | {r["temporal"]["passed"]} | {r["mesh"]["passed"]} | {r["accepted_for_unitcell_comparison"]} |')
    lines+=['','## Limits',*['- '+s for s in result['limitations']]]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('MATERIAL_INDEX_SWEEP_COMPLETE '+json.dumps(checked),flush=True)

if __name__=='__main__':main()
