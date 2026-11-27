"""Spatial audit of ten periodic nearest-neighbor pairs from the lens layout.

Pairs reduce CPU cost relative to 2x2 patches. Vertical pairs are rotated as a
whole by -90 degrees into the same 700x350 nm solver domain. This samples one
circular input, not all neighbors or whole-lens performance.
"""
from pathlib import Path
import json,time,argparse
import numpy as np
from loguru import logger
from run_unitcell import build,flux
from check_neighbors import raster,verify_raster

BASE=Path(__file__).parent;OUT=BASE/'neighbor_audit';OUT.mkdir(exist_ok=True)
TARGETS=[('center_smooth',4,4,False),('center_change',0,0,True),
         ('middle_smooth',-10,10,False),('middle_change',-15,0,True),
         ('middle_y',0,22,False),('middle_lower',20,-15,True),
         ('edge_right',34,5,False),('edge_left',-34,5,True),
         ('edge_top',5,35,True),('edge_bottom',-10,-35,False)]

def select_cases():
    g=np.load(BASE/'mapped_dhpsf/mapped_geometry.npz')
    lib=json.loads((BASE/'mapped_dhpsf/results.json').read_text())['library']
    ids=np.full(g['aperture'].shape,-1);ids[g['aperture']]=g['library_id']
    angles=np.zeros(ids.shape);angles[g['aperture']]=g['rotation_rad']
    eligible={i for i,r in enumerate(lib) if r.get('grid_nm')==12.5}
    pool=[]
    for j in range(ids.shape[0]-1):
        for i in range(ids.shape[1]-1):
            for axis,(dj,di) in enumerate([(0,1),(1,0)]):
                keys=[int(ids[j,i]),int(ids[j+dj,i+di])]
                if not set(keys)<=eligible:continue
                x=float((g['x_m'][i]+g['x_m'][i+di])*5e5)
                y=float((g['y_m'][j]+g['y_m'][j+dj])*5e5)
                if np.hypot(x,y)>39:continue
                theta=np.array([angles[j,i],angles[j+dj,i+di]])
                c=np.array([complex(lib[k]['c_real'],lib[k]['c_imag']) for k in keys])*np.exp(-2j*theta)
                if abs(c.mean())<.25:continue # Avoid ill-conditioned phase near zero transmitted amplitude.
                score=float(np.mean(abs(c-c.mean())**2))
                pool.append(dict(i=i,j=j,axis=axis,ids=keys,theta=theta,x_um=x,y_um=y,contrast=score))
    cases=[];used=set()
    for name,tx,ty,change in TARGETS:
        nearby=[p for p in pool if (p['i'],p['j'],p['axis']) not in used and np.hypot(p['x_um']-tx,p['y_um']-ty)<3.]
        assert nearby, name
        if change:p=max(nearby,key=lambda q:q['contrast'])
        else:p=min(nearby,key=lambda q:np.hypot(q['x_um']-tx,q['y_um']-ty))
        used.add((p['i'],p['j'],p['axis']))
        pillars=[]
        for cell,(k,t) in enumerate(zip(p['ids'],p['theta'])):
            r=lib[k]
            pillars.append(dict(cell_x=cell,cell_y=0,width_nm=r['width_nm'],length_nm=r['length_nm'],
                                theta_rad=float(t-p['axis']*np.pi/2),
                                **{key:r[key] for key in ['c_real','c_imag','a_real','a_imag']}))
        cases.append(dict(name=name,x_um=p['x_um'],y_um=p['y_um'],original_pair_axis='y' if p['axis'] else 'x',
                          selection='high local contrast within 3 µm' if change else 'nearest eligible pair',
                          contrast=p['contrast'],pillars=pillars))
    return cases

def evaluate(case,solve,epsilon,dims,uniform,bare,sinc,tb,duration,input_hand=1):
    inv,mask=raster(epsilon('bare'),dims,case['pillars'],12.5)
    start=time.perf_counter();up,tr,xz,tail=tuple(np.asarray(v) for v in solve(inv))
    T=flux(tr)/sinc;R=-flux(up-uniform[0])/sinc;T0=flux(tr.mean(axis=(3,4),keepdims=True))/sinc
    be=bare[1][0,0,:2].mean(axis=(1,2,3));assert abs(be[1]/be[0]+input_hand*1j)<.01
    e=tr[0,0,:2].mean(axis=(1,2,3))/be[0]
    c=np.sqrt(tb)*(e[0]-input_hand*1j*e[1])/2;a=np.sqrt(tb)*(e[0]+input_hand*1j*e[1])/2
    cp=np.mean([complex(p['c_real'],p['c_imag'])*np.exp(-input_hand*2j*p['theta_rad']) for p in case['pillars']])
    row=dict(**case,duration_fs=duration,input_hand=input_hand,transmission=T,reflection=R,energy_balance=T+R,
             passes_energy=bool(abs(T+R-1)<.005),final_max_e=float(tail),runtime_s=time.perf_counter()-start,
             zeroth_order_transmission=T0,other_order_transmission=T-T0,
             predicted_cross_power=float(abs(cp)**2),measured_cross_power=float(abs(c)**2),
             power_difference_pp=float(100*(abs(c)**2-abs(cp)**2)),phase_difference_deg=float(np.angle(c/cp,deg=True)),
             complex_relative_error=float(abs(c-cp)/abs(cp)),
             measured_c_real=float(c.real),measured_c_imag=float(c.imag),
             field_power_vs_flux_error=float(abs(c)**2+abs(a)**2-T0))
    np.savez_compressed(OUT/f"{case['name']}_{duration:g}fs.npz",upstream=up,transmitted=tr,occupied=mask)
    return row

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--select-only',action='store_true')
    parser.add_argument('--max-duration',type=int,default=1600)
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    cases=select_cases();(OUT/'selected_cases.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
    if args.select_only:
        print(json.dumps([dict(name=c['name'],x=c['x_um'],y=c['y_um'],axis=c['original_pair_axis'],shapes=[(p['width_nm'],p['length_nm']) for p in c['pillars']]) for c in cases],indent=2));return
    logger.remove();verify_raster()
    if args.resume and (OUT/'references.npz').exists():
        refs=np.load(OUT/'references.npz');uniform=(refs['uniform_upstream'],);bare=(None,refs['bare_transmitted'])
    else:
        solve,epsilon,dims,_=build(12.5,80,'circular',periods=(2,1))
        uniform=tuple(np.asarray(v) for v in solve(epsilon('homogeneous')))
        bare=tuple(np.asarray(v) for v in solve(epsilon('bare')))
    sinc=flux(uniform[0]);tb=flux(bare[1])/sinc
    np.savez_compressed(OUT/'references.npz',uniform_upstream=uniform[0],bare_transmitted=bare[1])
    assert abs(tb-4*1.46/(1+1.46)**2)<.002
    histories=json.loads((OUT/'histories.json').read_text()) if args.resume and (OUT/'histories.json').exists() else {c['name']:[] for c in cases}
    def resolved(case):
        hs=histories[case['name']]
        if not hs or not hs[-1]['passes_energy']:return False
        if hs[-1]['final_max_e']<.02:return True
        if len(hs)<2 or not hs[-2]['passes_energy']:return False
        c0=complex(hs[-2]['measured_c_real'],hs[-2]['measured_c_imag']);c1=complex(hs[-1]['measured_c_real'],hs[-1]['measured_c_imag'])
        return abs(np.angle(c1/c0,deg=True))<1 and abs(hs[-1]['measured_cross_power']-hs[-2]['measured_cross_power'])<.005
    pending=[c for c in cases if not resolved(c)]
    for duration in [400,800,1600,3200]:
        if duration>args.max_duration or not pending:break
        todo=[c for c in pending if not histories[c['name']] or histories[c['name']][-1]['duration_fs']<duration]
        if not todo:continue
        solve,epsilon,dims,_=build(12.5,duration,'circular',periods=(2,1))
        for case in todo:
            row=evaluate(case,solve,epsilon,dims,uniform,bare,sinc,tb,duration)
            histories[case['name']].append(row)
            (OUT/'histories.json').write_text(json.dumps(histories,indent=2),encoding='utf-8')
            short={k:row[k] for k in ['name','duration_fs','passes_energy','phase_difference_deg','power_difference_pp','final_max_e','runtime_s']}
            print(json.dumps(short),flush=True)
        pending=[c for c in cases if not resolved(c)]
    results=[histories[c['name']][-1] for c in cases]
    result=dict(cases=results,history_file=str(OUT/'histories.json'),unresolved=[c['name'] for c in pending],
                method='10 spatially selected periodic 2-pillar supercells, 12.5 nm mesh, one circular input.',
                resolved_criterion='Energy closure <0.5%, plus low remaining field <0.02 OR two energy-valid integration windows with phase drift <1° and cross-power drift <0.5 pp. This is a screening criterion, not asymptotic proof.',
                limitations=['The 110×260 nm library entry uses a 10 nm grid and is excluded from this mesh-matched audit.',
                             'Sparse, deliberately selected samples are not an aperture-weighted estimate.',
                             'Periodic pairs omit the full 2D neighborhood. Vertical pairs are rotated 90 degrees as a whole.',
                             'Discrepancies combine coupling, rotation staircasing, finite duration and periodic-pair diffraction.',
                             'Whole-lens ≈60% efficiency remains a Jones/Fresnel prediction.'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('AUDIT_FINISHED '+json.dumps(dict(count=len(results),unresolved=result['unresolved'])),flush=True)

if __name__=='__main__':main()
