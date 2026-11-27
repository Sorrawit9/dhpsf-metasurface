"""Nine-entry n=2.2 trial library. Never replaces the existing n=2 chip/library."""
from pathlib import Path
import csv,json,time,shutil
import numpy as np
import jax
import jax.numpy as jnp
import psutil
from loguru import logger
from run_unitcell import build
from chunked_unitcell import advance
from material_index_sweep import replace_pillar_index
from library_trial_metrics import extract,compare

B=Path(__file__).parent;OUT=B/'library_n22_trial_20261015'
CASES=[(w,l) for w in [75,100,125] for l in [200,225,250]]

def tag(w,l):return f'{w}x{l}'

def save_row(folder,duration,raw,ref,tail,source):
    up,tr,xz=raw
    row=extract(up,tr,ref['upstream'],ref['bare_e'])
    row.update(duration_fs=duration,final_max_e=float(tail),source=source)
    row['legacy_absolute_tail_gate']=row['final_max_e']<.02
    np.savez_compressed(folder/f'time{duration}.npz',upstream=up,transmitted=tr,xz=xz)
    (folder/f'time{duration}.json').write_text(json.dumps(row,indent=2))
    return row

def main():
    logger.remove();OUT.mkdir(exist_ok=True);assert len(psutil.Process().cpu_affinity())==8
    assert json.loads((OUT/'polarization_validation.json').read_text())['passed']
    manifest=dict(n=2.2,n_is_assumed=True,grid_nm=12.5,height_nm=1000,pitch_nm=350,wavelength_nm=532,
        silica_n=1.46,cpu_ids=psutil.Process().cpu_affinity(),cases_nm=CASES,durations_fs=[400,800,1600],
        source='Normal incidence silica to air; circular input; diagonal Jones recovered using mirror symmetry.',
        phase_reference='Bare silica/air interface at same detector plane; amplitudes normalized to incident power per axis.',
        criteria=dict(max_axis_energy_error=.005,max_temporal_power_change=.005,max_axis_phase_change_deg=2),
        acceptance='Trial use requires time and axis-energy gates and no raw transmission overshoot at final time.',
        mesh_validation='Only 100x225 has a separate 8.333 nm check; other shapes remain single-grid trials.',
        original_library_preserved=True)
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    if not (OUT/'reference.npz').exists():shutil.copy2(B/'material_index_20261015/long800/reference.npz',OUT/'reference.npz')
    ref=np.load(OUT/'reference.npz')
    objects,template,cfg,key,epsilon=build(12.5,1600,'circular',return_setup=True)
    # No donation here: template leaves are reused to initialize subsequent cases.
    step=jax.jit(lambda a,s,e:advance(a,s,e,objects,cfg,key))
    all_rows=[];tick=time.perf_counter()
    for case_index,(w,l) in enumerate(CASES):
        folder=OUT/tag(w,l);folder.mkdir(exist_ok=True)
        if (folder/'entry.json').exists():
            all_rows.append(json.loads((folder/'entry.json').read_text()));continue
        samples=[]
        if (w,l)==(100,225):
            for duration,parent in [(400,B/'material_index_20261015/screen400'),
                (800,B/'material_index_20261015/long800'),(1600,B/'material_time_20261015/time1600')]:
                source=parent/'n2.2_100x225.npz';raw=np.load(source)
                previous=json.loads(source.with_suffix('.json').read_text())
                samples.append(save_row(folder,duration,(raw['upstream'],raw['transmitted'],raw['xz']),ref,
                    previous['final_max_e'],str(source)))
        else:
            inv=replace_pillar_index(epsilon('pillar',w,l),2.2)
            expected_voxels=round(w/12.5)*round(l/12.5)*80
            assert int(np.isclose(inv,1/2.2**2,atol=1e-7,rtol=0).sum())==expected_voxels
            arrays=template.aset('inv_permittivities',jnp.asarray(inv)).reset();start=0
            checkpoint=OUT/'checkpoint.npz'
            if checkpoint.exists():
                with np.load(checkpoint) as saved:
                    if str(saved['case'])==tag(w,l):
                        leaves,structure=jax.tree.flatten(arrays)
                        arrays=jax.tree.unflatten(structure,[jnp.asarray(saved[f'a{i}']) for i in range(len(leaves))])
                        start=int(saved['step'])
            for duration in [400,800,1600]:
                if (folder/f'time{duration}.json').exists():
                    samples.append(json.loads((folder/f'time{duration}.json').read_text()));continue
                target=round(duration*1e-15/float(cfg.time_step_duration))
                assert start<=target
                stride=round(100e-15/float(cfg.time_step_duration))
                while start<target:
                    end=min(start+stride,target)
                    _,arrays=step(arrays,jnp.int32(start),jnp.int32(end));jax.block_until_ready(arrays.fields.E);start=end
                    progress=dict(case=tag(w,l),completed_cases=len(all_rows),total_cases=9,
                        total_time_fs=start*float(cfg.time_step_duration)*1e15,elapsed_s=time.perf_counter()-tick)
                    (OUT/'STATUS.json').write_text(json.dumps(progress,indent=2))
                    print('LIBRARY_PROGRESS '+json.dumps(progress),flush=True)
                raw=tuple(np.asarray(arrays.detector_states[k]['phasor']) for k in ['upstream','transmitted','xz'])
                samples.append(save_row(folder,duration,raw,ref,jnp.max(jnp.abs(arrays.fields.E)),'New continued FDTDX run'))
                leaves,_=jax.tree.flatten(arrays)
                np.savez_compressed(OUT/'checkpoint.tmp.npz',case=tag(w,l),step=start,
                    **{f'a{i}':np.asarray(value) for i,value in enumerate(leaves)})
                (OUT/'checkpoint.tmp.npz').replace(checkpoint)
                print('LIBRARY_MILESTONE '+tag(w,l)+' '+str(duration),flush=True)
        temporal=compare(samples[-2],samples[-1]);entry=dict(samples[-1])
        entry.update(width_nm=w,length_nm=l,n=2.2,grid_nm=12.5,height_nm=1000,pitch_nm=350,
            temporal_check=temporal,accepted_for_trial=bool(temporal['passed'] and not entry['raw_power_overshoot']),
            mesh_checked=(w,l)==(100,225),off_diagonal_jones='Assumed zero by unrotated mirror symmetry; linear-source check performed on 100x225 only.')
        entry['status']='USABLE_TRIAL' if entry['accepted_for_trial'] else 'NEEDS_MORE_VALIDATION'
        (folder/'entry.json').write_text(json.dumps(entry,indent=2));all_rows.append(entry)
        (OUT/'entries_progress.json').write_text(json.dumps(all_rows,indent=2))
        print('LIBRARY_ENTRY '+json.dumps({k:entry[k] for k in ['width_nm','length_nm','cross_power','phase_mod_pi_deg','max_axis_energy_error','accepted_for_trial']}),flush=True)
    accepted=[r for r in all_rows if r['accepted_for_trial']]
    high=[r for r in accepted if r['cross_power']>=.7]
    phases=np.sort([r['phase_mod_pi_deg'] for r in high])
    coverage=dict(threshold_cross_power=.7,count=len(high),largest_phase_gap_mod_pi_deg=float(np.diff(np.r_[phases,phases[0]+180]).max()) if len(phases) else 180.)
    result=dict(status='COMPLETE_TRIAL',manifest=manifest,entries=all_rows,accepted_count=len(accepted),coverage=coverage,
        limitations=['Nine sparse geometries do not establish complete joint-phase coverage.',
          'Trial acceptance is temporal/energy screening; eight geometries have no second-grid check.',
          'Residual-field decay is separate from target-frequency convergence.',
          'No neighbor-coupling, full-chip, fabrication or measured-index validation in this library.'])
    (OUT/'library_all.json').write_text(json.dumps(result,indent=2))
    (OUT/'library_usable_trial.json').write_text(json.dumps(dict(manifest=manifest,entries=accepted),indent=2))
    fields=['width_nm','length_nm','amplitude_x','phase_x_deg','amplitude_y','phase_y_deg','power_x','power_y',
        'cross_power','co_power','phase_mod_pi_deg','max_axis_energy_error','raw_power_overshoot','accepted_for_trial','mesh_checked','status']
    with (OUT/'library.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(all_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for ax,key,title in zip(axs[:2],['cross_power','phase_mod_pi_deg'],['Converted incident power (%)','Converted phase modulo 180 (deg)']):
        arr=np.array([[next(r for r in all_rows if (r['width_nm'],r['length_nm'])==(w,l))[key] for l in [200,225,250]] for w in [75,100,125]])
        if key=='cross_power':arr*=100
        im=ax.imshow(arr,origin='lower',aspect='auto',cmap='viridis');fig.colorbar(im,ax=ax)
        ax.set(xticks=[0,1,2],xticklabels=[200,225,250],yticks=[0,1,2],yticklabels=[75,100,125],xlabel='L (nm)',ylabel='W (nm)',title=title)
        for row in all_rows:
            x=[200,225,250].index(row['length_nm']);y=[75,100,125].index(row['width_nm'])
            value=row[key]*(100 if key=='cross_power' else 1)
            ax.text(x,y,f'{value:.1f}'+(' *' if not row['accepted_for_trial'] else ''),ha='center',va='center',color='white')
    for r in all_rows:
        axs[2].scatter(r['phase_x_deg'],r['phase_y_deg'],s=40+140*r['cross_power'],marker='o' if r['accepted_for_trial'] else 'x',color='tab:blue' if r['accepted_for_trial'] else 'tab:red')
        axs[2].annotate(f'{r["width_nm"]}x{r["length_nm"]}',(r['phase_x_deg'],r['phase_y_deg']),xytext=(3,3),textcoords='offset points',fontsize=7)
    axs[2].set(xlabel='x phase (deg)',ylabel='y phase (deg)',title='Joint phase samples / red x: needs checks');axs[2].grid(alpha=.2)
    fig.suptitle('Trial library / assumed n=2.2 / 12.5 nm grid / 1.6 ps / * needs more validation')
    fig.savefig(OUT/'library_overview.png',dpi=160);plt.close(fig)
    lines=['# Nine-entry n=2.2 trial library','',f'Usable trial entries: {len(accepted)} / 9','',
        '| W x L nm | Cross % | Phase x deg | Phase y deg | Max axis energy error % | Time check | Trial usable |',
        '|---|---:|---:|---:|---:|---|---|']
    for r in all_rows:lines.append(f'| {r["width_nm"]} x {r["length_nm"]} | {100*r["cross_power"]:.3f} | {r["phase_x_deg"]:.3f} | {r["phase_y_deg"]:.3f} | {100*r["max_axis_energy_error"]:.3f} | {r["temporal_check"]["passed"]} | {r["accepted_for_trial"]} |')
    lines+=['',json.dumps(coverage,indent=2),'',*result['limitations']]
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    (OUT/'STATUS.json').write_text(json.dumps(dict(status='COMPLETE_TRIAL',accepted_count=len(accepted),total_cases=9),indent=2))
    print('LIBRARY_COMPLETE '+json.dumps(dict(accepted_count=len(accepted),coverage=coverage)),flush=True)

if __name__=='__main__':main()
