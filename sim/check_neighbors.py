"""Periodic 2x2 layout-patch check against local Jones predictions.

Compare the transmitted zeroth diffraction order, not individual cells at a
remote plane. The supercell supports additional propagating diffraction orders.
"""
from pathlib import Path
import json,time
import argparse
import numpy as np
import jax.numpy as jnp
from loguru import logger
from run_unitcell import build,flux,N_SIN,INTERFACE_Z,HEIGHT,PITCH

BASE=Path(__file__).parent
OUT=BASE/'neighbor_check';OUT.mkdir(exist_ok=True)

def select_patch():
    result=json.loads((BASE/'mapped_dhpsf/results.json').read_text())
    g=np.load(BASE/'mapped_dhpsf/mapped_geometry.npz')
    mask=g['aperture'];ids=np.full(mask.shape,-1);ids[mask]=g['library_id']
    angles=np.zeros(mask.shape);angles[mask]=g['rotation_rad']
    allowed={i for i,r in enumerate(result['library']) if (r['width_nm'],r['length_nm']) in [(75,250),(62.5,262.5),(62.5,225),(87.5,225)]}
    candidates=[]
    for j in range(ids.shape[0]-1):
        for i in range(ids.shape[1]-1):
            keys=ids[j:j+2,i:i+2]
            radius=np.hypot(g['x_m'][i],g['y_m'][j])
            if not 5e-6<radius<30e-6 or not set(keys.ravel())<=allowed or len(set(keys.ravel()))<2:continue
            coeff=np.array([complex(result['library'][k]['c_real'],result['library'][k]['c_imag']) for k in keys.ravel()])
            response=coeff*np.exp(-2j*angles[j:j+2,i:i+2].ravel())
            score=float(np.mean(abs(response-response.mean())**2))
            candidates.append((score,j,i))
    assert candidates
    # A strong local contrast is a stress check, not a representative average.
    score,j,i=max(candidates)
    pillars=[]
    for dy in range(2):
        for dx in range(2):
            row=result['library'][ids[j+dy,i+dx]]
            pillars.append(dict(cell_x=dx,cell_y=dy,width_nm=row['width_nm'],length_nm=row['length_nm'],
                                theta_rad=float(angles[j+dy,i+dx]),c_real=row['c_real'],c_imag=row['c_imag'],
                                a_real=row['a_real'],a_imag=row['a_imag']))
    return pillars,dict(x_um=float(g['x_m'][i]*1e6),y_um=float(g['y_m'][j]*1e6),contrast_score=score)

def raster(bare_eps,dims,pillars,grid):
    eps=np.array(bare_eps[0]);dx=grid*1e-9
    x=(np.arange(dims[0])+.5)*dx;y=(np.arange(dims[1])+.5)*dx
    xx,yy=np.meshgrid(x,y,indexing='ij')
    occupied=np.zeros(dims[:2],bool)
    for p in pillars:
        x0=(p['cell_x']+.5)*PITCH;y0=(p['cell_y']+.5)*PITCH
        t=p['theta_rad'];u=(xx-x0)*np.cos(t)+(yy-y0)*np.sin(t);v=-(xx-x0)*np.sin(t)+(yy-y0)*np.cos(t)
        # Half-open intervals give the same odd-cell-count placement as the
        # original unrotated library (e.g. 62.5 nm occupies five cells).
        hw=p['width_nm']*1e-9/2;hh=p['length_nm']*1e-9/2
        m=(u>=-hw-1e-15)&(u<hw-1e-15)&(v>=-hh-1e-15)&(v<hh-1e-15)
        assert not np.any(occupied&m)
        occupied|=m
    # bare_eps is inverse permittivity, so assign inverse SiNx permittivity.
    slab=eps[:,:,round(INTERFACE_Z/dx):round((INTERFACE_Z+HEIGHT)/dx)]
    slab[occupied]=1/N_SIN**2
    return jnp.asarray(eps)[None],occupied

def verify_raster():
    dims=(56,56,280);bare=np.ones((1,*dims),np.float32)
    for w,h in [(75,250),(62.5,262.5),(87.5,225)]:
        scene=[dict(cell_x=i,cell_y=j,width_nm=w,length_nm=h,theta_rad=0.) for j in range(2) for i in range(2)]
        _,mask=raster(bare,dims,scene,12.5)
        assert mask.sum()==4*round(w/12.5)*round(h/12.5)
        for i in range(2):
            for j in range(2):
                local=mask[i*28:(i+1)*28,j*28:(j+1)*28]
                expected=np.zeros((28,28),bool);wx=round(w/12.5);wy=round(h/12.5)
                expected[(28-wx)//2:(28-wx)//2+wx,(28-wy)//2:(28-wy)//2+wy]=True
                assert np.array_equal(local,expected)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--duration',type=float,default=400)
    parser.add_argument('--only-mixed',action='store_true');args=parser.parse_args()
    logger.remove();grid=12.5
    verify_raster()
    pillars,location=select_patch()
    library=json.loads((BASE/'mapped_dhpsf/results.json').read_text())['library']
    ref=next(r for r in library if r['width_nm']==75 and r['length_nm']==250)
    control=[dict(cell_x=i,cell_y=j,width_nm=75,length_nm=250,theta_rad=0.,**{k:ref[k] for k in ['c_real','c_imag','a_real','a_imag']}) for j in range(2) for i in range(2)]
    solve,epsilon,dims,_=build(grid,80,'circular',periods=(2,2))
    uniform=tuple(np.asarray(v) for v in solve(epsilon('homogeneous')))
    bare=tuple(np.asarray(v) for v in solve(epsilon('bare')))
    sinc=flux(uniform[0]);tb=flux(bare[1])/sinc
    be=bare[1][0,0,:2].mean(axis=(1,2,3));ratio=be[1]/be[0]
    assert abs(ratio+1j)<.01
    solve,epsilon,dims,_=build(grid,args.duration,'circular',periods=(2,2))
    results=[]
    for name,scene in ([('mixed',pillars)] if args.only_mixed else [('uniform_control',control),('mixed',pillars)]):
        inv_eps,mask=raster(epsilon('bare'),dims,scene,grid)
        tick=time.perf_counter();up,tr,xz,tail=tuple(np.asarray(v) for v in solve(inv_eps))
        T=flux(tr)/sinc;R=-flux(up-uniform[0])/sinc
        tr0=tr.mean(axis=(3,4),keepdims=True)
        T0=flux(tr0)/sinc
        out=tr[0,0,:2].mean(axis=(1,2,3))/be[0]
        c_meas=np.sqrt(tb)*(out[0]-1j*out[1])/2
        a_meas=np.sqrt(tb)*(out[0]+1j*out[1])/2
        c_pred=np.mean([complex(p['c_real'],p['c_imag'])*np.exp(-2j*p['theta_rad']) for p in scene])
        a_pred=np.mean([complex(p['a_real'],p['a_imag']) for p in scene])
        row=dict(scene=name,duration_fs=args.duration,grid_nm=grid,pillars=scene,
                 location=location if name=='mixed' else None,transmission=T,reflection=R,energy_balance=T+R,
                 passes_energy=bool(abs(T+R-1)<.005),zeroth_order_transmission=T0,
                 other_order_transmission=T-T0,
                 cross_zeroth_power_measured=float(abs(c_meas)**2),cross_zeroth_power_predicted=float(abs(c_pred)**2),
                 cross_phase_difference_deg=float(np.angle(c_meas/c_pred,deg=True)),
                 cross_complex_relative_error=float(abs(c_meas-c_pred)/abs(c_pred)),
                 co_complex_relative_error=float(abs(a_meas-a_pred)/abs(a_pred)),
                 final_max_e=float(tail),runtime_s=time.perf_counter()-tick,
                 field_power_vs_flux_error=float(abs(c_meas)**2+abs(a_meas)**2-T0))
        results.append(row)
        np.savez_compressed(OUT/f'{name}_{args.duration:g}fs.npz',upstream=up,transmitted=tr,occupied=mask)
        (OUT/f'results_{args.duration:g}fs.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print(json.dumps(row,indent=2),flush=True)
    (OUT/'METHOD.md').write_text('Periodic 700 × 700 nm supercell; four pillars from the generated lens layout. Assumed lossless n=2 SiNx on n=1.46 silica. Normal circular incidence; 12.5 nm Cartesian mesh. Compare the zeroth transmitted order against the coherent mean of independent-cell Jones predictions. The selected mixed patch maximizes local contrast among a restricted set of four nonresonant geometries within radius 5–30 µm; it is a stress sample, not a lens-wide estimate. Rotation staircasing, material assumptions, periodic patch repetitions, finite duration and near-neighbor coupling can all affect the discrepancy. A uniform four-pillar control checks the enlarged-domain implementation.\n',encoding='utf-8')

if __name__=='__main__':main()
