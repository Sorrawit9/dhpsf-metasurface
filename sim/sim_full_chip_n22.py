"""Full reconstructed chip: full Jones library + ASM; no all-chip Maxwell."""
from pathlib import Path
import json,time,hashlib,gc
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim_full_chip as old
from rotated_material_trial import rotate_jones

B=Path(__file__).parent
OUT=B/'full_chip_n22_dx125_20261024'
U=np.array([[1,1],[1j,-1j]])/np.sqrt(2)

def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')

def status(stage,**kw):
    obj=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**kw)
    write('STATUS.json',obj);print(json.dumps(obj),flush=True)

def load_library():
    paths=[B/'library_n22_consolidated_20261018/library.json',B/'library_n22_gapfill_20261018/results.json']
    entries=[e for p in paths for e in json.loads(p.read_text())['entries'] if e['accepted_for_trial']]
    assert len(entries)==12
    J=np.array([np.array(e['jones_real'])+1j*np.array(e['jones_imag']) for e in entries])
    C=U.conj().T@J@U
    write('library.json',dict(entries=entries,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))
    return entries,J,C

def mapping(C,pl,pr):
    cp=C[:,1,0,None];cm=C[:,0,1,None]
    b=cp*np.exp(-1j*pl.ravel())+cm.conj()*np.exp(1j*pr.ravel())
    cost=2+abs(cp)**2+abs(cm)**2-2*abs(b)
    idx=np.argmin(cost,axis=0)
    theta=-np.angle(b[idx,np.arange(idx.size)])/2
    return idx.reshape(pl.shape).astype(np.uint8),theta.reshape(pl.shape).astype(np.float32)

def check_mapping(J,C):
    rng=np.random.default_rng(24)
    pl=rng.uniform(-np.pi,np.pi,19);pr=rng.uniform(-np.pi,np.pi,19)
    ids,t=mapping(C,pl,pr)
    for k in range(len(pl)):
        actual=U.conj().T@rotate_jones(J[ids[k]],np.rad2deg(t[k]))@U
        assert np.allclose(actual[1,0],C[ids[k],1,0]*np.exp(2j*t[k]),atol=1e-6)
        assert np.allclose(actual[0,1],C[ids[k],0,1]*np.exp(-2j*t[k]),atol=1e-6)
        cost=abs(actual[1,0]-np.exp(1j*pl[k]))**2+abs(actual[0,1]-np.exp(1j*pr[k]))**2
        angles=np.linspace(-np.pi/2,np.pi/2,4097)
        brute=np.min(abs(C[:,1,0,None]*np.exp(2j*angles)-np.exp(1j*pl[k]))**2+abs(C[:,0,1,None]*np.exp(-2j*angles)-np.exp(1j*pr[k]))**2)
        assert cost<=brute+1e-6
    return dict(random_mapping_cases=19,analytic_vs_brute_force=True,full_matrix_rotation=True)

def construct(entries,C):
    n=int(np.floor(old.SIZE/old.PITCH));axis=(np.arange(n)-(n-1)/2)*old.PITCH
    ids=np.empty((n,n),np.uint8);theta=np.empty((n,n),np.float32)
    err=[0.,0.];counts=np.zeros(len(entries),np.int64)
    for start in range(0,n,64):
        sl=slice(start,min(start+64,n));pl=old.channel_phase(axis,'LCP',sl);pr=old.channel_phase(axis,'RCP',sl)
        idx,t=mapping(C,pl,pr);ids[sl]=idx;theta[sl]=t
        counts+=np.bincount(idx.ravel(),minlength=len(entries))
        for k,(target,a,b) in enumerate([(pl,1,0),(pr,0,1)]):
            v=C[idx,a,b]*np.exp((2j if k==0 else -2j)*t)
            err[k]+=float(np.sum(np.angle(v*np.exp(-1j*target)).astype(np.float64)**2))
        if start%512==0:status('MAPPING',rows_completed=sl.stop,rows_total=n)
    np.savez_compressed(OUT/'pillar_layout.npz',axis_um=axis,library_id=ids,rotation_rad=theta,
        width_nm=np.array([e['width_nm'] for e in entries]),length_nm=np.array([e['length_nm'] for e in entries]),height_nm=1000,pitch_nm=350)
    write('layout_manifest.json',dict(shape=[n,n],nanopillar_sites=n*n,width_um=n*old.PITCH,height_nm=1000,pitch_nm=350,n_post=2.2,
        grid_of_source_FDTD_nm=12.5,shape_counts=counts.tolist(),phase_rms_deg=[np.sqrt(e/(n*n))*180/np.pi for e in err],
        windows_um=80,LCP_complete_windows=324,RCP_complete_windows=289,RCP_partial_boundary_windows=72,
        orientation_pattern_deg=np.rad2deg(old.PATTERN).tolist(),layout='Reconstructed square windows; not original GDS. One common physical layout for both circular channels.'))
    return axis,ids,theta

def main():
    OUT.mkdir(exist_ok=True);tick=time.perf_counter()
    protected=[B/'phase_library.json',B/'mapped_dhpsf/pillar_layout.csv',B/'full_chip_sim_v2/results.json']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    entries,J,C=load_library();checks=check_mapping(J,C)
    saved=OUT/'pillar_layout.npz'
    if saved.exists():
        with np.load(saved) as g:axis=g['axis_um'];ids=g['library_id'];theta=g['rotation_rad']
    else:axis,ids,theta=construct(entries,C)
    n=len(axis);area=n*n*old.PITCH**2;H=old.asm_transfer(old.N,old.PITCH*1e-6)
    rows=[];energy_checks=[]
    for angle in [0.,1.,9.4]:
        status('PROPAGATING',tilt_deg=angle)
        ramp=np.exp(2j*np.pi/old.WL*np.sin(np.deg2rad(angle))*axis).astype(np.complex64)[None,:]
        cam={};lp=np.zeros((old.N,old.N),np.float32)
        # Output plus: diagonal for plus input; cross for minus input.
        # Output minus: cross for plus input; diagonal for minus input.
        pure=[np.zeros_like(lp),np.zeros_like(lp)]
        input_norm=[0.,0.];lp_input=0.
        for out in [0,1]:
            fields=[];pupils=[]
            for inp in [0,1]:
                v=C[ids,out,inp].astype(np.complex64)
                if out!=inp:v*=np.exp((2j if out==1 else -2j)*theta).astype(np.complex64)
                p=(v*ramp).astype(np.complex64);input_norm[inp]+=float(np.sum(abs(p)**2,dtype=np.float64))
                f=old.propagate(p,H);power=float(np.sum(abs(f)**2,dtype=np.float64));incoming=float(np.sum(abs(p)**2,dtype=np.float64))
                assert power<=incoming*(1+3e-5)
                energy_checks.append(dict(tilt_deg=angle,out=out,inp=inp,input_norm=incoming,output_norm=power))
                pure[inp]+=abs(f)**2;fields.append(f);pupils.append(p)
            lp+=.5*abs(fields[0]+fields[1])**2
            lp_input+=float(np.sum(.5*abs(pupils[0]+pupils[1])**2,dtype=np.float64))
            del fields,pupils,f,p,v;gc.collect()
        for name,I,norm in [('LCP',pure[0],input_norm[0]),('RCP',pure[1],input_norm[1]),('LP',lp,lp_input)]:
            camera=old.camera_integrate(I);total=float(np.sum(I,dtype=np.float64));collected=float(camera.sum(dtype=np.float64))
            assert total<=norm*(1+3e-5) and collected<=total*old.PITCH**2*(1+3e-5)
            assert np.isfinite(camera).all() and camera.min()>=0
            cam[name]=camera
            rows.append(dict(tilt_x_deg=angle,input=name,input_pupil_norm_fraction=norm/n**2,
                scalar_output_norm_fraction=total/n**2,camera_window_fraction_of_incident=collected/area,
                camera_window_retention=collected/(total*old.PITCH**2)))
        np.savez_compressed(OUT/f'camera_tilt_{angle:g}.npz',**cam,pixel_pitch_um=old.PIXEL,camera_axis_um=(np.arange(old.CAM_N)-(old.CAM_N-1)/2)*old.PIXEL)
        write('partial_results.json',rows);del lp,pure,cam,camera,I;gc.collect()
    del H;gc.collect()
    axis_cam=(np.arange(old.CAM_N)-(old.CAM_N-1)/2)*old.PIXEL
    fig,axs=plt.subplots(2,3,figsize=(13,8),layout='constrained')
    for j,a in enumerate([0,1,9.4]):
        with np.load(OUT/f'camera_tilt_{a:g}.npz') as g:I=g['LP']
        axs[0,j].imshow(I/I.max(),origin='lower',extent=[axis_cam[0],axis_cam[-1]]*2,cmap='magma',vmin=0,vmax=1)
        axs[0,j].set_title(f'Whole chip, LP input, synthetic tilt {a:g} deg')
        m=abs(axis_cam)<130;v=axis_cam[m]
        axs[1,j].imshow((I/I.max())[np.ix_(m,m)],origin='lower',extent=[v[0],v[-1]]*2,cmap='magma',vmin=0,vmax=1)
        axs[1,j].set_title('Central crop')
    for ax in axs.ravel():ax.set(xlabel='x (um)',ylabel='y (um)')
    fig.suptitle('n=2.2 / 12-shape library / full reconstructed 1.44 mm chip\nFull Jones + scalar ASM + 1.67 um pixels; not all-chip Maxwell')
    fig.savefig(OUT/'whole_chip_camera.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,data,title,cmap in zip(axs,[ids[::8,::8],np.rad2deg(theta[::8,::8]),old.channel_phase(axis,'LCP',slice(None,None,8))[:,::8]],['Shape index (0-11)','Post rotation (deg)','LCP target phase (rad)'],['tab20','twilight','twilight']):
        im=ax.imshow(data,origin='lower',extent=[axis[0],axis[-1]]*2,cmap=cmap);ax.set(title=title,xlabel='x (um)',ylabel='y (um)');fig.colorbar(im,ax=ax,shrink=.7)
    fig.savefig(OUT/'whole_chip_layout.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(12,8),layout='constrained')
    for i,folder in enumerate([B/'full_chip_sim_v2',OUT]):
        with np.load(folder/'camera_tilt_0.npz') as g:
            for j,ch in enumerate(['LCP','RCP','LP']):
                I=g[ch];m=abs(axis_cam)<130;v=axis_cam[m]
                axs[i,j].imshow((I/I.max())[np.ix_(m,m)],origin='lower',extent=[v[0],v[-1]]*2,cmap='magma')
                axs[i,j].set_title(f'{"Old n=2.0" if i==0 else "New n=2.2"} / {ch}')
    fig.suptitle('Zero-tilt camera central crop / each image normalized separately\nOld diagonal Jones approximation vs new full-Jones model; not an isolated index-only comparison')
    fig.savefig(OUT/'old_new_camera.png',dpi=170);plt.close(fig)
    preserved={str(p):hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p)] for p in protected};assert all(preserved.values())
    checks.update(energy_checks=energy_checks,protected_files_unchanged=preserved,finite_nonnegative_cameras=True)
    write('verification.json',checks)
    result=dict(probes=rows,nanopillar_sites=n*n,elapsed_seconds=time.perf_counter()-tick,full_chip_Maxwell_simulated=False,
        limitations=['Reconstructed phase windows and boundaries, not original GDS.','12.5 nm normal-incidence library; analytic rotation at every site.','Only one geometry rotation-screened at three angles; rotation mesh audit incomplete.','Local periodic approximation, no full-chip neighbor coupling.','Tilt imposed as a phase ramp; no angle-dependent Jones data or dynamic-range validation.','Scalar ASM, effective pitch cells; no detector noise, optical stack or decoder.','Camera collection is not focusing efficiency.'])
    write('results.json',result)
    lines=['# Whole reconstructed chip: n=2.2, mesh-library 12.5 nm','',f'Sites: {n*n:,}; width {n*old.PITCH:.3f} um; 12 shapes; wavelength 532 nm; distance 470 um.',
        '', '| Synthetic tilt (deg) | Input | Output norm (%) | Camera collected / incident (%) |','|---|---|---:|---:|']
    for r in rows:lines.append(f"| {r['tilt_x_deg']} | {r['input']} | {100*r['scalar_output_norm_fraction']:.4f} | {100*r['camera_window_fraction_of_incident']:.4f} |")
    lines+=['','## Limits',*['- '+s for s in result['limitations']],'','Verification: sampled mapping vs brute force; direct matrix rotations; propagation energy; camera integrals; original files preserved.']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    status('COMPLETE',elapsed_seconds=result['elapsed_seconds'],mapped_sites=n*n)

if __name__=='__main__':main()
