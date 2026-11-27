"""Map accepted additions and re-run the same chip optics and fixed-ROI audit."""
from pathlib import Path
import json,time,gc,shutil,hashlib
import numpy as np
from scipy import fft
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim_full_chip as chip
from map_dual_mask import choose,verify_mapping
from leakage_mapping import choose_penalized
from audit_whole_lens_efficiency import asm_transfer

B=Path(__file__).parent;ROOT=B/'leakage_search_20261015';OUT=ROOT/'design';OUT.mkdir(exist_ok=True)

def propagate(pupil,H):
    n=len(pupil);field=np.zeros(H.shape,np.complex64);N=len(H)
    field[N//2-n//2:N//2+n//2,N//2-n//2:N//2+n//2]=pupil
    field=fft.fft2(field,workers=4,overwrite_x=True);field*=H
    return fft.ifft2(field,workers=4,overwrite_x=True)

def construct(lib,weight=0.):
    cc=np.array([complex(r['c_real'],r['c_imag']) for r in lib]);aa=np.array([complex(r['a_real'],r['a_imag']) for r in lib])
    n=int(chip.SIZE/chip.PITCH);axis=(np.arange(n)-(n-1)/2)*chip.PITCH
    ids=np.empty((n,n),np.uint8);theta=np.empty((n,n),np.float32)
    verify_mapping()
    for start in range(0,n,128):
        sl=slice(start,start+128);pl=chip.channel_phase(axis,'LCP',sl);pr=chip.channel_phase(axis,'RCP',sl)
        idx,t=choose_penalized(pl.ravel(),pr.ravel(),cc,aa,weight);ids[sl]=idx.reshape(pl.shape);theta[sl]=t.reshape(pl.shape)
    c=cc[ids].astype(np.complex64);a=aa[ids].astype(np.complex64)
    np.savez_compressed(OUT/'effective_chip_pupil.npz',axis_um=axis,library_id=ids,rotation_rad=theta,cross_coefficient=c,co_coefficient=a)
    counts=np.bincount(ids.ravel(),minlength=len(lib));(OUT/'library_usage.json').write_text(json.dumps([dict(width_nm=r['width_nm'],length_nm=r['length_nm'],count=int(k)) for r,k in zip(lib,counts)],indent=2))
    return axis,c,a,theta

def main():
    tick=time.perf_counter();validation=json.loads((ROOT/'validated_library.json').read_text())
    assert validation['accepted_additions'],'No validated additions; preserve baseline and investigate rather than declare improvement.'
    cpu=dict(pid=psutil.Process().pid,allowed_cpu_ids=psutil.Process().cpu_affinity());assert cpu['allowed_cpu_ids']==[0,1,2,3]
    (OUT/'cpu_runtime.json').write_text(json.dumps(cpu,indent=2))
    (OUT/'library.json').write_text(json.dumps(validation,indent=2))
    weight=validation.get('mapping_leakage_weight',0.)
    axis,c,a,theta=construct(validation['library'],weight);n=len(axis);incident=n*n*chip.PITCH**2
    H=asm_transfer(chip.N,chip.PITCH*1e-6);probes=[];flat_components={}
    for angle in [0.,1.,9.4]:
        ramp=np.exp(2j*np.pi/chip.WL*np.sin(np.deg2rad(angle))*axis).astype(np.complex64)[None,:]
        co=propagate(a*ramp,H);coI=abs(co)**2;cofull=float(coI.sum(dtype=np.float64)*chip.PITCH**2);camco=chip.camera_integrate(coI);del coI;gc.collect()
        lp=np.zeros(H.shape,np.float32);images={}
        for ch,hand in [('LCP',1),('RCP',-1)]:
            pupil=(c*np.exp(hand*2j*theta)*ramp).astype(np.complex64);cross=propagate(pupil,H);del pupil
            IC=abs(cross)**2;full=float(IC.sum(dtype=np.float64)*chip.PITCH**2)+cofull
            images[ch]=chip.camera_integrate(IC)+camco
            lp+=.5*abs(co+cross)**2
            probes.append(dict(tilt_x_deg=angle,input=ch,scalar_output_norm_fraction=full/incident,camera_window_fraction_of_incident=float(images[ch].sum(dtype=np.float64)/incident),limits='Synthetic phase ramp; normal-incidence Jones coefficients fixed.'))
            del IC,cross;gc.collect()
        images['LP']=chip.camera_integrate(lp)
        probes.append(dict(tilt_x_deg=angle,input='LP',scalar_output_norm_fraction=float(lp.sum(dtype=np.float64)*chip.PITCH**2/incident),camera_window_fraction_of_incident=float(images['LP'].sum(dtype=np.float64)/incident),coherent_input=True))
        assert all(np.isfinite(v).all() and v.min()>=0 for v in images.values())
        np.savez_compressed(OUT/f'camera_tilt_{angle:g}.npz',**images,pixel_pitch_um=chip.PIXEL,camera_axis_um=(np.arange(chip.CAM_N)-(chip.CAM_N-1)/2)*chip.PIXEL)
        if angle==0:
            flat_components=dict(co_camera=camco,cofull=cofull)
        print('NEW_CHIP_PROBE '+json.dumps(probes[-3:]),flush=True);del co,lp;gc.collect()
    del H;gc.collect()
    manifest=json.loads((B/'full_chip_sim_v2/layout_manifest.json').read_text());manifest['new_library_additions']=len(validation['accepted_additions'])
    (OUT/'layout_manifest.json').write_text(json.dumps(manifest,indent=2))
    results=dict(probes=probes,full_chip_Maxwell_simulated=False,library_additions=len(validation['accepted_additions']),mapping_leakage_weight=weight,elapsed_seconds=time.perf_counter()-tick,
                 scope='Same reconstructed chip phase targets and optical propagation; new accepted Jones entries. Material model remains assumed.')
    (OUT/'results.json').write_text(json.dumps(results,indent=2))
    # The ideal phase targets have not changed; retain the identical reference fields.
    import audit_chip_edges_energy as audit
    audit.OUT=ROOT/'design_edge_energy';audit.OUT.mkdir(exist_ok=True);chip.OUT=OUT
    for name in ['LCP_ideal_reference.npz','RCP_ideal_reference.npz']:shutil.copy2(B/'chip_edge_energy_audit'/name,audit.OUT/name)
    np.savez_compressed(audit.OUT/'co_camera.npz',camera=flat_components['co_camera'],full_plane_scalar_energy=flat_components['cofull'])
    meta=dict(fingerprint=audit.fingerprint(),incident_scalar_area_um2=incident,pupil_co_scalar_norm=float(np.sum(abs(a)**2,dtype=np.float64)*chip.PITCH**2),
              pupil_cross_scalar_norm=float(np.sum(abs(c)**2,dtype=np.float64)*chip.PITCH**2),co_full_plane_scalar_energy=flat_components['cofull'],
              ideal_reference_reused_from=str(B/'chip_edge_energy_audit'),reason='Identical chip/channel phase targets, pitch, FFT, wavelength, focus and camera sampling.')
    (audit.OUT/'cache_manifest.json').write_text(json.dumps(meta,indent=2))
    audit.main()
    final=json.loads((audit.OUT/'results.json').read_text());before=json.loads((B/'chip_edge_energy_audit/results.json').read_text());comparison=[]
    for ch in ['LCP','RCP']:
        old=next(b for b in before['energy_budgets'] if b['channel']==ch)['radii'][1]['partition_of_incident']
        new=next(b for b in final['energy_budgets'] if b['channel']==ch)['radii'][1]['partition_of_incident']
        comparison.append(dict(channel=ch,before=old,after=new,useful_gain_percentage_points=100*(new['useful_cross']-old['useful_cross']),leakage_change_percentage_points=100*(new['co_leakage']-old['co_leakage'])))
    improved=all(v['useful_gain_percentage_points']>0 and v['leakage_change_percentage_points']<0 for v in comparison)
    outcome=dict(status='IMPROVED_OPTICAL_MODEL' if improved else 'NO_CONFIRMED_IMPROVEMENT_RETAIN_BASELINE',comparison=comparison,
                 original_outputs_preserved=True,registration_flags=final['registration_flags'],original_GDS_reproduced=False,full_chip_Maxwell_simulated=False,
                 mapping_leakage_weight=weight,limitations=validation['limitations']+final['limitations'],source_library_sha256=hashlib.sha256((ROOT/'validated_library.json').read_bytes()).hexdigest())
    (ROOT/'FINAL_RESULTS.json').write_text(json.dumps(outcome,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    x=np.arange(2)
    for ax,metric,title in [(axes[0],'useful_cross','Useful converted light / 4 um disks'),(axes[1],'co_leakage','Co-polarized leakage')]:
        ax.bar(x-.18,[100*v['before'][metric] for v in comparison],width=.36,label='Original')
        ax.bar(x+.18,[100*v['after'][metric] for v in comparison],width=.36,label='Expanded library')
        ax.set(xticks=x,xticklabels=['LCP','RCP'],ylabel='Incident scalar norm (%)',title=title);ax.legend()
    fig.suptitle('Same reconstructed chip and measurement definition / model predictions')
    fig.savefig(ROOT/'before_after.png',dpi=170);plt.close(fig)
    lines=['# Completed leakage-reduction iteration','',outcome['status'],'',
           '| Channel | Useful light before | Useful light after | Leakage before | Leakage after |', '|---|---:|---:|---:|---:|']
    for v in comparison:lines.append(f'| {v["channel"]} | {100*v["before"]["useful_cross"]:.2f}% | {100*v["after"]["useful_cross"]:.2f}% | {100*v["before"]["co_leakage"]:.2f}% | {100*v["after"]["co_leakage"]:.2f}% |')
    lines+=['','The fixed ROI, incident normalization, complete-aperture count, camera sampling and ideal phase targets are unchanged. All improvements above refer to the optical model, not measured chip efficiency.',
            '', '## Qualification limits','',*['- '+s for s in outcome['limitations']],
            '', 'Geometry draft: design/effective_chip_pupil.npz plus design/library.json. The axis, library index and rotation arrays specify each post; no fabrication-ready GDS is claimed.']
    (ROOT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('DESIGN_ITERATION_FINISHED '+json.dumps(outcome),flush=True)

if __name__=='__main__':main()
