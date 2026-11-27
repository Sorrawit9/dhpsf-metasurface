"""Steps 1-2 only: edge PSFs and a defined, camera-resolution scalar energy budget."""
from pathlib import Path
import gc,json,time,hashlib
import numpy as np
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import sim_full_chip as chip
from audit_whole_lens_efficiency import asm_transfer
from chip_energy_metrics import memory_light_intensity,pixel_disk_weights,energy_partition
from fit_psf_pair import fit_pair
from psf_template_registration import register_template,overlap_weights
from diagnose_chip_orientation import crop
from test_chip_energy_metrics import check

B=Path(__file__).parent;OUT=B/'chip_edge_energy_audit';OUT.mkdir(exist_ok=True)
RADII=[3.,4.,5.]

def centres(ch):return np.arange(-680,681,80) if ch=='LCP' else np.arange(-640,641,80)

def fingerprint():
    h=hashlib.sha256()
    for p in [chip.OUT/'effective_chip_pupil.npz',B/'sim_full_chip.py',B/'audit_whole_lens_efficiency.py',B/'chip_energy_metrics.py']:
        h.update(p.read_bytes())
    return h.hexdigest()

def acquire(source):
    ready=OUT/'cache_manifest.json'
    if ready.exists():
        saved=json.loads(ready.read_text())
        if saved['fingerprint']==source:return saved
    assert psutil.virtual_memory().available>2.5*2**30,'Not enough available RAM for the bounded FFT workspace'
    g=np.load(chip.OUT/'effective_chip_pupil.npz');axis=g['axis_um'];a=g['co_coefficient'];c=g['cross_coefficient']
    area=axis.size**2*chip.PITCH**2
    meta=dict(fingerprint=source,incident_scalar_area_um2=area,
              pupil_co_scalar_norm=float(np.sum(abs(a)**2,dtype=np.float64)*chip.PITCH**2),
              pupil_cross_scalar_norm=float(np.sum(abs(c)**2,dtype=np.float64)*chip.PITCH**2))
    del c;gc.collect();H=asm_transfer(chip.N,chip.PITCH*1e-6)
    I=memory_light_intensity(a,H);del a;gc.collect()
    co_energy=float(I.sum(dtype=np.float64)*chip.PITCH**2);camco=chip.camera_integrate(I);del I;gc.collect()
    np.savez_compressed(OUT/'co_camera.npz',camera=camco,full_plane_scalar_energy=co_energy)
    meta['co_full_plane_scalar_energy']=co_energy
    print('CO_CAMERA_ACQUIRED',flush=True)
    fa=(np.arange(chip.N)-chip.N/2+.5)*chip.PITCH
    for ch in ['LCP','RCP']:
        p=np.empty((axis.size,axis.size),np.complex64)
        for start in range(0,axis.size,128):
            sl=slice(start,start+128);p[sl]=np.exp(1j*chip.channel_phase(axis,ch,sl))
        I=memory_light_intensity(p,H);del p;gc.collect()
        ideal_energy=float(I.sum(dtype=np.float64)*chip.PITCH**2);camera=chip.camera_integrate(I)
        patches=[];xx=[];yy=[];coords=[]
        for cy in centres(ch):
            for cx in centres(ch):
                i=int(np.searchsorted(fa,cx))-64;j=int(np.searchsorted(fa,cy))-64
                patches.append(I[j:j+128,i:i+128].copy());xx.append(fa[i:i+128]-cx);yy.append(fa[j:j+128]-cy);coords.append([cx,cy])
        np.savez_compressed(OUT/f'{ch}_ideal_reference.npz',camera=camera,templates=np.stack(patches),
                            x=np.array(xx),y=np.array(yy),centres_um=np.array(coords),full_plane_scalar_energy=ideal_energy)
        del I,patches,xx,yy,camera;gc.collect()
        print(f'IDEAL_REFERENCES_ACQUIRED {ch}',flush=True)
    del H;gc.collect();ready.write_text(json.dumps(meta,indent=2));return meta

def group(cx,cy,ch):
    edge=680 if ch=='LCP' else 640
    if abs(cx)==edge and abs(cy)==edge:return 'corner'
    if abs(cx)==edge or abs(cy)==edge:return 'edge'
    if max(abs(cx),abs(cy))<=160:return 'centre'
    return 'interior'

def main():
    tick=time.perf_counter();check();source=fingerprint();meta=acquire(source)
    cpu=json.loads((B/'cpu4_runtime.json').read_text());assert cpu['allowed_cpu_ids']==[0,1,2,3]
    (OUT/'cpu_runtime.json').write_text(json.dumps(cpu,indent=2))
    co=np.load(OUT/'co_camera.npz');camco=co['camera'];area=meta['incident_scalar_area_um2'];cofull=float(co['full_plane_scalar_energy'])
    original=np.load(chip.OUT/'camera_tilt_0.npz');axis=original['camera_axis_um']
    old=json.loads((chip.OUT/'results.json').read_text());allrows=[];budgets=[];gallery={};summaries=[]
    for ch in ['LCP','RCP']:
        total=original[ch];raw=total.astype(np.float64)-camco
        negative=float(-np.minimum(raw,0).sum());cross=np.maximum(raw,0)
        assert negative/area<1e-6,'Unexpected negative converted-camera intensity after co subtraction'
        ref=np.load(OUT/f'{ch}_ideal_reference.npz');idealcam=ref['camera'];count=len(ref['centres_um']);rows=[]
        idealrefs=[];regfail=[]
        for k,(cx,cy) in enumerate(ref['centres_um']):
            I,x,y=crop(total,axis,cx,cy);IC,_,_=crop(cross,axis,cx,cy);IA,_,_=crop(camco,axis,cx,cy);II,_,_=crop(idealcam,axis,cx,cy)
            fit=fit_pair(II,x,y);assert fit['converged'],(ch,cx,cy,'ideal localization')
            points=fit['points_um'];assert np.max(abs(np.array(points)))<10,'ROI centre outside expected pair'
            template=ref['templates'][k];tx=ref['x'][k];ty=ref['y'][k]
            projected=overlap_weights(ty,y)@template@overlap_weights(tx,x).T
            assert np.max(abs(projected-II/chip.PIXEL**2))/projected.max()<1e-4
            reg=register_template(template,tx,ty,I,x,y)
            if not reg['converged'] and not reg['fit_at_rigid_bound']:
                retry=register_template(template,tx,ty,I,x,y,tolerance=1e-7)
                change=abs(retry['rotation_deg']-reg['rotation_deg'])
                # Bilinear image interpolation has derivative knots. Accept a
                # relaxed optimizer stop only with explicitly stable rotation.
                if retry['converged'] and not retry['fit_at_rigid_bound'] and change<.02:
                    retry.update(strict_attempt_rotation_deg=reg['rotation_deg'],strict_attempt_nfev=reg['nfev'],retry_rotation_change_deg=change)
                    reg=retry
            if not reg['converged'] or reg['fit_at_rigid_bound']:regfail.append([int(cx),int(cy)])
            energies={}
            for radius in RADII:
                weights=pixel_disk_weights(x,y,points,radius)
                energies[str(radius)]=dict(cross=float(np.sum(IC*weights)),co=float(np.sum(IA*weights)),ideal=float(np.sum(II*weights)))
            row=dict(channel=ch,centre_um=[int(cx),int(cy)],group=group(cx,cy,ch),
                     ideal_spot_centres_local_um=points,energy=energies,registration=reg,
                     useful_cross_per_nominal_80um_cell=energies['4.0']['cross']/6400.,
                     useful_cross_relative_to_ideal=energies['4.0']['cross']/energies['4.0']['ideal'])
            rows.append(row)
            if k%50==0:print(f'AUDIT {ch} {k+1}/{count}',flush=True)
        norm=next(r['scalar_output_norm_fraction'] for r in old['probes'] if r['tilt_x_deg']==0 and r['input']==ch)
        full_total=norm*area;full_cross=full_total-cofull
        assert full_cross<=meta['pupil_cross_scalar_norm']+area*1e-4
        per_radius=[]
        for radius in RADII:
            useful=sum(r['energy'][str(radius)]['cross'] for r in rows)
            useful_co=sum(r['energy'][str(radius)]['co'] for r in rows)
            ideal_useful=sum(r['energy'][str(radius)]['ideal'] for r in rows)
            part=energy_partition(full_cross,cofull,useful,area)
            assert abs(sum(part.values())-1)<1e-10
            per_radius.append(dict(radius_um=radius,partition_of_incident=part,co_in_spot_ROIs_fraction_of_incident=useful_co/area,
                                   ideal_complete_ROI_fraction_of_incident=ideal_useful/area,
                                   useful_cross_relative_to_ideal=useful/ideal_useful))
        budget=dict(channel=ch,complete_apertures=count,partial_boundary_ROIs_excluded=72 if ch=='RCP' else 0,
                    radii=per_radius,camera_window_cross_fraction=float(cross.sum()/area),
                    camera_window_co_fraction=float(camco.sum(dtype=np.float64)/area),negative_camera_subtraction_fraction=negative/area,
                    full_plane_cross_fraction=full_cross/area,full_plane_co_fraction=cofull/area,
                    useful_scope='Sum of disjoint ROIs around complete-aperture spot pairs, divided by incident scalar norm over the whole chip.')
        budgets.append(budget)
        for label in ['centre','perimeter','corner','interior']:
            selected=[r for r in rows if (r['group'] in ['edge','corner'] if label=='perimeter' else r['group']==label)]
            good=[r for r in selected if r['registration']['converged'] and not r['registration']['fit_at_rigid_bound']]
            summaries.append(dict(channel=ch,region=label,count=len(selected),registered=len(good),
                                  median_abs_differential_rotation_deg=float(np.median([abs(r['registration']['rotation_deg']) for r in good])) if good else None,
                                  p95_abs_differential_rotation_deg=float(np.percentile([abs(r['registration']['rotation_deg']) for r in good],95)) if good else None,
                                  median_template_rmse=float(np.median([r['registration']['normalized_rmse_after'] for r in good])) if good else None,
                                  median_useful_cross_per_nominal_cell=float(np.median([r['useful_cross_per_nominal_80um_cell'] for r in selected])),
                                  median_useful_cross_relative_to_ideal=float(np.median([r['useful_cross_relative_to_ideal'] for r in selected]))))
        center=min([r for r in rows if r['group']=='centre'],key=lambda r:np.linalg.norm(np.array(r['centre_um'])-([40,40] if ch=='LCP' else [80,80])))
        edge=max([r for r in rows if r['group']=='edge'],key=lambda r:r['registration']['normalized_rmse_after'])
        corner=min([r for r in rows if r['group']=='corner'],key=lambda r:r['useful_cross_relative_to_ideal'])
        gallery[ch]=[center,edge,corner]
        allrows.extend(rows);(OUT/f'{ch}_apertures.json').write_text(json.dumps(rows,indent=2))
        print('CHANNEL_ENERGY '+json.dumps(budget),flush=True)
        if regfail:print('REGISTRATION_FLAGS '+json.dumps({ch:regfail}),flush=True)
        del ref;gc.collect()
    result=dict(status='COMPLETE_STEPS_1_2',energy_budgets=budgets,region_summaries=summaries,
                complete_apertures_measured=len(allrows),registration_flags=sum(not r['registration']['converged'] or r['registration']['fit_at_rigid_bound'] for r in allrows),
                definition=dict(primary_ROI='Union of two 4 um radius disks centred on ideal-reference fitted spot positions; fixed for the actual image.',
                                other_radii_um=[3,5],pixel_assignment='32x32 area fractions within each 1.67 um camera pixel, assuming uniform intensity within that pixel.',
                                normalization='Incident scalar norm: actual model chip area 4114^2*(0.35 um)^2; NOT Maxwell Poynting flux.',
                                useful='Converted-polarization intensity inside complete-aperture spot ROIs.',
                                other_cross='Converted intensity elsewhere in the full FFT plane; includes sidelobes, background, partial edge spots and light outside camera.',
                                co_leakage='Orthogonal co-polarized scalar intensity over the full FFT plane; including any inside spot ROIs.',
                                remainder='Unaccounted scalar norm, not an independently measured material absorption.'),
                limitations=['Only pure LCP/RCP inputs at zero imposed tilt; no new noise, LP budget or decoder validation.',
                             'RCP has 289 complete apertures and 72 partial boundary windows; partial spots are excluded from useful ROIs, but remain in the energy denominator and other-cross category.',
                             'Local 80x80 um normalization is a spatial diagnostic; coherent array light cannot be assigned uniquely to individual lenses.',
                             'ROI choice and pixel sampling affect energy values. Grid/FFT convergence and new FDTDX neighbor simulations (steps 3-4) were not run.',
                             'Ideal and actual models share reconstructed layout, assumed material library and omitted package stack; no claim of measured chip efficiency.'],
                cpu_cores=4,geometry_changed=False,elapsed_seconds=time.perf_counter()-tick,
                source_fingerprint=source,source_camera_sha256=hashlib.sha256((chip.OUT/'camera_tilt_0.npz').read_bytes()).hexdigest(),
                analysis_hashes={name:hashlib.sha256((B/name).read_bytes()).hexdigest() for name in ['audit_chip_edges_energy.py','psf_template_registration.py','fit_psf_pair.py','chip_energy_metrics.py']},
                peak_process_working_set_GiB=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)/2**30)
    assert len(allrows)==613
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    plot(result,allrows,gallery,original)
    report(result)
    print('STEPS_1_2_FINISHED '+json.dumps({'elapsed_seconds':result['elapsed_seconds'],'apertures':len(allrows),'registration_flags':result['registration_flags']}),flush=True)

def plot(result,rows,gallery,camera):
    fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained');axis=camera['camera_axis_um']
    for j,ch in enumerate(['LCP','RCP']):
        for k,(name,row) in enumerate(zip(['Centre','Edge: largest residual','Corner: lowest energy ratio'],gallery[ch])):
            cx,cy=row['centre_um'];I,x,y=crop(camera[ch],axis,cx,cy);ax=axes[j,k]
            ax.imshow(I/I.max(),origin='lower',extent=[x[0]-.835,x[-1]+.835,y[0]-.835,y[-1]+.835],cmap='gray',interpolation='nearest',vmin=0,vmax=1)
            for p in row['ideal_spot_centres_local_um']:ax.add_patch(Circle(p,4,fill=False,color='cyan',lw=1))
            ax.set(xlabel='local x (um)',ylabel='local y (um)')
            ax.set_title(f'{ch}: {name}\n({cx}, {cy}) um\nRotation vs ideal: {row["registration"]["rotation_deg"]:+.2f} deg',fontsize=10)
    fig.suptitle('Same 30 um PSF window: centre, edge, corner\nCyan: fixed ideal-reference disks (radius 4 um); panels individually peak-normalized')
    fig.savefig(OUT/'centre_edge_corner_psfs.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    colours=['#2668c9','#9ba9bf','#e09b37','#e5e5e5'];labels=['Useful converted light','Other converted light','Co-polarized leakage','Unaccounted scalar norm']
    for j,b in enumerate(result['energy_budgets']):
        part=b['radii'][1]['partition_of_incident'];bottom=0
        for (key,v),colour,label in zip(part.items(),colours,labels):
            axes[0].bar(j,100*v,bottom=bottom,color=colour,label=label if j==0 else None)
            if v>.03:axes[0].text(j,bottom+50*v,f'{100*v:.1f}%',ha='center',va='center',fontsize=10)
            bottom+=100*v
        axes[1].plot(RADII,[100*r['partition_of_incident']['useful_cross'] for r in b['radii']],'o-',label=b['channel'])
    axes[0].set(xticks=[0,1],xticklabels=['LCP','RCP'],ylabel='Percent of incident scalar norm',ylim=(0,104),title='Full-chip accounting / 4 um radius ROIs');axes[0].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.1))
    axes[1].set(title='Useful-light estimate depends on ROI definition',xlabel='Radius of each spot disk (um)',ylabel='Useful converted light / whole-chip incident (%)');axes[1].legend()
    fig.suptitle('Optical-model energy estimate; camera-pixel ROI integration\nRCP partial boundary spots are excluded from useful light; not measured Maxwell efficiency')
    fig.savefig(OUT/'energy_budget.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,9),layout='constrained')
    for j,ch in enumerate(['LCP','RCP']):
        rr=[r for r in rows if r['channel']==ch];n=len(centres(ch));lo,hi=centres(ch)[[0,-1]]
        values=np.array([100*r['useful_cross_per_nominal_80um_cell'] for r in rr]).reshape(n,n)
        delta=np.array([r['registration']['rotation_deg'] if r['registration']['converged'] and not r['registration']['fit_at_rigid_bound'] else np.nan for r in rr]).reshape(n,n)
        for k,(A,title,cmap) in enumerate([(values,'Useful light per nominal cell (%)','viridis'),(delta,'Rotation relative to ideal (deg)','RdBu_r')]):
            im=axes[j,k].imshow(A,origin='lower',extent=[lo-40,hi+40,lo-40,hi+40],cmap=cmap);axes[j,k].set(title=f'{ch}: {title}',xlabel='aperture x (um)',ylabel='aperture y (um)');fig.colorbar(im,ax=axes[j,k])
    fig.suptitle('All 613 complete apertures / spatial diagnostics, not independent lens efficiencies')
    fig.savefig(OUT/'chip_spatial_metrics.png',dpi=170);plt.close(fig)

def report(r):
    lines=['# Steps 1-2: edge PSFs and defined scalar energy accounting','',
           f'Completed {r["complete_apertures_measured"]} complete apertures, four CPU cores. Registration flags: {r["registration_flags"]}. This audit does not alter its input geometry.',
           '', '## Definition','',*['- '+k+': '+str(v) for k,v in r['definition'].items()],
           '', '## Whole-chip energy / primary 4 um radius disks','',
           '| Input | Useful converted | Other converted | Co leakage | Unaccounted scalar norm | Ideal useful ROI fraction |',
           '|---|---:|---:|---:|---:|---:|']
    for b in r['energy_budgets']:
        v=b['radii'][1];p=v['partition_of_incident'];lines.append(f'| {b["channel"]} | {100*p["useful_cross"]:.2f}% | {100*p["other_cross"]:.2f}% | {100*p["co_leakage"]:.2f}% | {100*p["unaccounted_scalar_norm"]:.2f}% | {100*v["ideal_complete_ROI_fraction_of_incident"]:.2f}% |')
    lines+=['','## Centre versus perimeter','', '| Input | Region | Count | Median absolute differential rotation | Median template RMSE / peak | Median useful / nominal 80 um cell | Median useful / ideal ROI energy |', '|---|---|---:|---:|---:|---:|---:|']
    for v in r['region_summaries']:
        if v['region'] not in ['centre','perimeter','corner']:continue
        lines.append(f'| {v["channel"]} | {v["region"]} | {v["count"]} | {v["median_abs_differential_rotation_deg"]:.3f} deg | {v["median_template_rmse"]:.4f} | {100*v["median_useful_cross_per_nominal_cell"]:.2f}% | {100*v["median_useful_cross_relative_to_ideal"]:.2f}% |')
    lines+=['','## ROI sensitivity (not a grid convergence test)','', '| Input | Radius | Useful converted / whole-chip incident |','|---|---:|---:|']
    for b in r['energy_budgets']:
        for v in b['radii']:lines.append(f'| {b["channel"]} | {v["radius_um"]:.0f} um | {100*v["partition_of_incident"]["useful_cross"]:.2f}% |')
    lines+=['','## Limits','',*['- '+s for s in r['limitations']],
            '',f'Elapsed: {r["elapsed_seconds"]:.1f} s. Peak process working set: {r["peak_process_working_set_GiB"]:.2f} GiB. Timing covers computation before final plot/report rendering.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':main()
