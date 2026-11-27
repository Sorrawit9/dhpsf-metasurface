"""Representative 12.5nm Maxwell screening; explicit temporal and bare-interface gates.

Not fabrication yield or all-geometries validation. Leaves production files alone.
"""
from pathlib import Path
import inspect,json,time,gc,traceback
from datetime import datetime,timezone
import numpy as np
import jax
import jax.numpy as jnp
from loguru import logger
import run_unitcell as unit
from chunked_unitcell import advance,restore_leaves
from yee_material import staggered_inverse_permittivity
from full_jones_metrics import extract_full,compare_full,flux
from rotated_material_trial import rotate_jones

B=Path(__file__).parent;O=B/'physics_screen_n22_20261024';GRID=12.5
U=np.array([[1,1],[1j,-1j]])/np.sqrt(2)

def write(p,obj):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2),encoding='utf-8');q.replace(p)
def status(stage,**kw):
    obj=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**kw);write(O/'STATUS.json',obj);print(json.dumps(obj),flush=True)

def build(angle,periods,pol):
    # Keep existing solver unmodified. Add a tilted source and consistent Bloch k.
    from fdtdx.core.misc import tilted_polarization_vectors
    vec=tilted_polarization_vectors(direction='+',propagation_axis=2,fixed_E_polarization_vector=(1,0,0),fixed_H_polarization_vector=None,azimuth_radians=np.deg2rad(angle),elevation_radians=0.,dtype=jnp.float32)[2]
    k=np.asarray(vec)*2*np.pi/unit.WL*unit.N_SILICA
    src=inspect.getsource(unit.build)
    src=src.replace("override_types={k: 'periodic' for k in ('min_x','max_x','min_y','max_y')},", "override_types={k: ('bloch' if ANGLE else 'periodic') for k in ('min_x','max_x','min_y','max_y')}, bloch_vector=KVEC,")
    src=src.replace("fixed_E_polarization_vector=vector, normalize_by_energy=False,", "fixed_E_polarization_vector=vector, normalize_by_energy=False, azimuth_angle=ANGLE,")
    assert 'bloch_vector=KVEC' in src and 'azimuth_angle=ANGLE' in src
    env=dict(vars(unit),ANGLE=angle,KVEC=tuple(float(v) for v in k));exec(compile(src,'<screen_build>','exec'),env)
    obj,template,cfg,key,eps=env['build'](GRID,3200,pol,periods=periods,return_setup=True)
    step=jax.jit(lambda a,s,e:advance(a,s,e,obj,cfg,key))
    return template,cfg,eps,step,k

def material(bare,scene):
    a=np.asarray(bare).copy();nx,ny=a.shape[1:3];x=(np.arange(nx)+.5)*GRID;y=(np.arange(ny)+.5)*GRID
    X,Y=np.meshgrid(x,y,indexing='ij');occupied=np.zeros((nx,ny),bool)
    for p in scene:
        xx=X-(p.get('cell_x',0)+.5)*350;yy=Y-(p.get('cell_y',0)+.5)*350;t=np.deg2rad(p.get('rotation_deg',0))
        u=xx*np.cos(t)+yy*np.sin(t);v=-xx*np.sin(t)+yy*np.cos(t)
        w=p['width_nm'];l=p['length_nm'];mask=(u>=-w/2-1e-8)&(u<w/2-1e-8)&(v>=-l/2-1e-8)&(v<l/2-1e-8)
        assert not np.any(mask&occupied);occupied|=mask
        slab=a[0,:,:,round(1100/GRID):round((1100+p.get('height_nm',1000))/GRID)];slab[mask]=1/p.get('n',2.2)**2
    return staggered_inverse_permittivity(a),occupied

def sample(folder,pol,duration,model,inv,arrays,start):
    template,cfg,_,step,_=model;target=round(duration*1e-15/float(cfg.time_step_duration));snap=folder/f'{pol}_{duration}.npz'
    if snap.exists():return dict(np.load(snap)),arrays,start
    assert start<=target
    stride=round(200e-15/float(cfg.time_step_duration))
    while start<target:
        end=min(start+stride,target);_,arrays=step(arrays,jnp.int32(start),jnp.int32(end));jax.block_until_ready(arrays.fields.E);start=end
        status('RUNNING',case=folder.name,axis=pol,time_fs=start*float(cfg.time_step_duration)*1e15)
    data={k:np.asarray(arrays.detector_states[k]['phasor']) for k in ['upstream','transmitted','xz']};data['tail']=float(jnp.max(jnp.abs(arrays.fields.E)))
    np.savez_compressed(snap,**data)
    leaves,_=jax.tree.flatten(arrays);tmp=folder/f'checkpoint_{pol}.tmp.npz'
    np.savez_compressed(tmp,step=start,**{f'a{i}':np.asarray(v) for i,v in enumerate(leaves)});tmp.replace(folder/f'checkpoint_{pol}.npz')
    return data,arrays,start

def initial(folder,pol,model,inv):
    arrays=model[0].aset('inv_permittivities',jnp.asarray(inv)).reset();p=folder/f'checkpoint_{pol}.npz';start=0
    if p.exists():
        with np.load(p) as g:
            leaves,tree=jax.tree.flatten(arrays);arrays=jax.tree.unflatten(tree,restore_leaves(g,leaves));start=int(g['step'])
        assert np.array_equal(np.asarray(arrays.inv_permittivities),inv)
    return arrays,start

def scenes():
    jobs=[]
    for angle in [22.5,67.5]:jobs.append(dict(name=f'rotation_{angle:g}',kind='rotation',angle=0,periods=(1,1),scene=[dict(width_nm=100,length_nm=225,rotation_deg=angle)]))
    for key,base in [('width_nm',100),('length_nm',225),('height_nm',1000)]:
        for d in [-12.5,12.5]:
            p=dict(width_nm=100,length_nm=225,height_nm=1000);p[key]=base+d
            jobs.append(dict(name=f'{key}_{base+d:g}',kind='dimension',angle=0,periods=(1,1),scene=[p]))
    for n in [2.15,2.25]:jobs.append(dict(name=f'index_{n:g}',kind='material',angle=0,periods=(1,1),scene=[dict(width_nm=100,length_nm=225,n=n)]))
    g=np.load(B/'full_chip_n22_dx125_20261024/pillar_layout.npz');ids=g['library_id'];theta=g['rotation_rad'];lib=json.loads((B/'full_chip_n22_dx125_20261024/library.json').read_text())['entries'];n=len(ids)
    # Sample actual adjacent posts around centre, middle and edge, selecting two
    # contrasting cases; selection is a stress probe, not a population estimate.
    pool=[]
    for cy,cx in [(n//2,n//2),(n//2,n//2+700),(n//2+1200,n//2-500)]:
        for j in range(cy-3,cy+4):
            for i in range(cx-3,cx+4):
                js=[];scene=[]
                for cell in [0,1]:
                    e=lib[int(ids[j,i+cell])];t=float(theta[j,i+cell]);J=np.array(e['jones_real'])+1j*np.array(e['jones_imag']);js.append(rotate_jones(J,np.rad2deg(t)));scene.append(dict(width_nm=e['width_nm'],length_nm=e['length_nm'],rotation_deg=float(np.rad2deg(t)),cell_x=cell))
                pool.append((float(np.linalg.norm(js[0]-js[1])),scene,np.mean(js,axis=0),[j,i]))
    for label,p in [('smooth',min(pool,key=lambda p:p[0])),('contrast',max(pool,key=lambda p:p[0]))]:
        jobs.append(dict(name='neighbor_'+label,kind='neighbor',angle=0,periods=(2,1),scene=p[1],predicted_jones_real=p[2].real.tolist(),predicted_jones_imag=p[2].imag.tolist(),layout_index=p[3]))
    # 9.4deg in the input glass; equivalent air angle is given in manifest.
    jobs.append(dict(name='oblique_glass9.4',kind='oblique',angle=9.4,periods=(1,1),scene=[dict(width_nm=100,length_nm=225)]))
    return jobs

def fresnel(angle,pol):
    a=np.deg2rad(angle);b=np.arcsin(1.46*np.sin(a));ci=np.cos(a);ct=np.cos(b)
    t=2*1.46*ci/(1.46*ci+ct) if pol=='y' else 2*1.46*ci/(ci+1.46*ct)
    return float(ct/(1.46*ci)*t*t),float(np.rad2deg(b))

def main():
    logger.remove();O.mkdir(exist_ok=True);jobs=scenes();write(O/'MANIFEST.json',dict(jobs=jobs,grid_nm=GRID,durations_fs=[800,1600,3200],temporal_power=.005,temporal_phase_deg=2,energy_error=.005,no_power_overshoot=True,
        scope='Representative screening, not all shapes/angles/materials or fabrication qualification. Oblique uses source tilt plus Bloch boundaries; bare Fresnel gate precedes post conclusions.'))
    models={};refs={};results=[]
    for job in jobs:
        folder=O/job['name'];folder.mkdir(exist_ok=True)
        if (folder/'entry.json').exists():results.append(json.loads((folder/'entry.json').read_text()));continue
        key=(job['angle'],*job['periods']);reference=[]
        for pol in ['x','y']:
            mk=(*key,pol)
            if mk not in models:models[mk]=build(job['angle'],job['periods'],pol)
            model=models[mk];eps=model[2];refdir=O/('reference_'+'_'.join(map(str,key)));refdir.mkdir(exist_ok=True)
            if mk not in refs:
                record={}
                for name in ['homogeneous','bare']:
                    inv=staggered_inverse_permittivity(eps(name));ff=refdir/name;ff.mkdir(exist_ok=True)
                    arrays,start=initial(ff,pol,model,inv);d,_,_=sample(ff,pol,800,model,inv,arrays,start);record[name]=d
                si=flux(record['homogeneous']['upstream']);T=flux(record['bare']['transmitted'])/si;R=-flux(record['bare']['upstream']-record['homogeneous']['upstream'])/si
                theory,outangle=fresnel(job['angle'],pol)
                gate=dict(measured_T=T,measured_R=R,energy_error=abs(T+R-1),theoretical_T=theory,transmission_error=abs(T-theory),passed=bool(abs(T+R-1)<.005 and abs(T-theory)<.005),output_angle_air_deg=outangle)
                write(refdir/f'gate_{pol}.json',gate)
                # Flux, not arithmetic mean E, is used for angled energy tests.
                ref=dict(upstream=record['homogeneous']['upstream'],bare_transmitted=record['bare']['transmitted'],bare_T=T,incident_flux=si,gate=gate)
                refs[mk]=ref
                del arrays,record;gc.collect()
            reference.append(refs[mk])
        if not all(r['gate']['passed'] for r in reference):
            row=dict(**job,status='REFERENCE_GATE_FAILED',accepted=False,reference_gates=[r['gate'] for r in reference]);write(folder/'entry.json',row);results.append(row);write(O/'results.json',dict(status='RUNNING',entries=results));continue
        histories=[];states={};material_masks={}
        for pol in ['x','y']:
            mk=(*key,pol);inv,mask=material(models[mk][2]('bare'),job['scene']);states[pol]=(*initial(folder,pol,models[mk],inv),inv);material_masks[pol]=mask
        np.savez_compressed(folder/'raster.npz',occupied=material_masks['x'])
        accepted=False;temporal=None
        for duration in [800,1600,3200]:
            runs=[]
            for col,pol in enumerate(['x','y']):
                arrays,start,inv=states[pol];d,arrays,start=sample(folder,pol,duration,models[(*key,pol)],inv,arrays,start);states[pol]=(arrays,start,inv);runs.append(d)
            T=[flux(d['transmitted'])/r['incident_flux'] for d,r in zip(runs,reference)]
            R=[-flux(d['upstream']-r['upstream'])/r['incident_flux'] for d,r in zip(runs,reference)]
            # Remove Bloch phase before zeroth-order E/H averaging at detector.
            processed=[];rr=[]
            for col,(d,ref) in enumerate(zip(runs,reference)):
                tr=d['transmitted'];bare=ref['bare_transmitted'];nx,ny=tr.shape[3:5];kv=models[(*key,['x','y'][col])][4]
                phase=np.exp(-1j*(kv[0]*(np.arange(nx)+.5)[:,None]+kv[1]*(np.arange(ny)+.5)[None,:])*GRID*1e-9)[None,None,None,:,:,None]
                dd=dict(d);dd['transmitted']=(tr*phase).mean(axis=(3,4),keepdims=True);processed.append(dd)
                rf=dict(ref,bare_e=(bare*phase)[0,0,col].mean());rr.append(rf)
            row=extract_full(processed,rr)
            row.update(transmission_x=T[0],transmission_y=T[1],reflection_x=R[0],reflection_y=R[1],max_axis_energy_error=max(abs(T[i]+R[i]-1) for i in [0,1]),raw_power_overshoot=bool(max(T)>1 or max(T)<0),duration_fs=duration,total_T=T,total_R=R,
                zeroth_order_T=[flux(p['transmitted'])/r['incident_flux'] for p,r in zip(processed,reference)])
            if job['angle']:
                # Tangential x/y norm is not a transverse circular-power basis at
                # oblique incidence. Suppress circular-conversion conclusions.
                for k in ['cross_plus_to_minus','cross_minus_to_plus','co_plus','co_minus','cross_power_mean']:row[k]=None
                row['conversion_note']='Oblique screen reports s/p transmission and phase only; circular conversion not inferred from tangential Ex/Ey.'
            histories.append(row);write(folder/f'time{duration}.json',row)
            if duration>=1600:
                if job['angle']:
                    pa=histories[-2];delta=max(abs(row[k]-pa[k]) for k in ['transmission_x','transmission_y']);phase=max(abs((row[k]-pa[k]+180)%360-180) for k in ['phase_x_deg','phase_y_deg']);energy=max(row['max_axis_energy_error'],pa['max_axis_energy_error'])<.005;temporal=dict(max_power_change=delta,max_diagonal_phase_change_deg=phase,axis_energy_gate=energy,passed=bool(delta<.005 and phase<2 and energy))
                else:temporal=compare_full(histories[-2],row)
                accepted=bool(temporal['passed'] and not row['raw_power_overshoot'])
                if accepted:break
        entry=dict(**job,measurements=row,temporal=temporal,accepted=accepted,status='TIME_SCREEN_PASSED' if accepted else 'TIME_SCREEN_FAILED_AT_CAP',history=histories,reference_gates=[r['gate'] for r in reference])
        if job['kind']=='neighbor':
            pred=np.array(job['predicted_jones_real'])+1j*np.array(job['predicted_jones_imag']);meas=np.array(row['jones_real'])+1j*np.array(row['jones_imag']);P=U.conj().T@pred@U;C=U.conj().T@meas@U
            entry['neighbor_comparison']=dict(max_cross_power_error=float(max(abs(abs(C[1,0])**2-abs(P[1,0])**2),abs(abs(C[0,1])**2-abs(P[0,1])**2))),max_cross_phase_error_deg=float(max(abs(np.angle(C[1,0]/P[1,0],deg=True)),abs(np.angle(C[0,1]/P[0,1],deg=True)))),note='Zeroth order only. Pair is periodically repeated; all propagating diffraction orders included in energy gate.')
        write(folder/'entry.json',entry);results.append(entry);write(O/'results.json',dict(status='RUNNING',entries=results));status('CASE_COMPLETE',case=job['name'],accepted=accepted,completed=len(results),total=len(jobs))
        del states,runs;gc.collect()
    write(O/'results.json',dict(status='COMPLETE_SCREENING',entries=results,limitations=['Representative single geometry tolerances and two periodic pairs only.','No fine-mesh convergence, measured material n/k or process yield.','Failure at cap remains a failure; no gate relaxation.','Oblique source/Bloch setup assessed first against bare-interface Fresnel flux.','Pass of a few probes does not validate the whole library or full-chip Maxwell.']))
    status('COMPLETE_SCREENING',cases=len(results),accepted=sum(r['accepted'] for r in results))

if __name__=='__main__':
    O.mkdir(exist_ok=True)
    try:main()
    except Exception:
        (O/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8');status('FAILED');raise
