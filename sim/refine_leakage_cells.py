"""Geometry-preserving finer-grid runs with cleared 80 fs normalization pulses."""
from pathlib import Path
import argparse,json,time,gc
import numpy as np
import psutil
from loguru import logger
from run_unitcell import build,flux,N_SIN,N_SILICA

B=Path(__file__).parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--grid',type=float,default=6.25);parser.add_argument('--duration',type=float,default=400)
    parser.add_argument('--shapes',nargs='+',required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output;out.mkdir(exist_ok=True,parents=True);logger.remove()
    shapes=[tuple(map(float,s.split('x'))) for s in args.shapes]
    assert all(np.isclose(v/args.grid,round(v/args.grid)) for p in shapes for v in p),'Geometry must lie exactly on both grids'
    cpu=dict(pid=psutil.Process().pid,allowed_cpu_ids=psutil.Process().cpu_affinity());assert cpu['allowed_cpu_ids']==[0,1,2,3]
    (out/'cpu_runtime.json').write_text(json.dumps(cpu,indent=2))
    cfg=dict(wavelength_nm=532,pitch_nm=350,height_nm=1000,sin_n=N_SIN,silica_n=N_SILICA,indices_are_assumed=True,
             source_polarization='circular',duration_fs=args.duration,normalization_duration_fs=80,grid_nm=args.grid,
             geometry_preserved=True,lossless=True,normalization_note='Pulse-mode detector DFT; 80 fs reference pulse is checked for field decay and bare-interface energy closure.')
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    solve,epsilon,_,_=build(args.grid,80,'circular')
    uniform=tuple(np.asarray(v) for v in solve(epsilon('homogeneous')))
    bare=tuple(np.asarray(v) for v in solve(epsilon('bare')))
    sinc=flux(uniform[0]);be=bare[1][0,0,:2].mean(axis=(1,2,3));ratio=uniform[0][0,0,:2].mean(axis=(1,2,3));q=ratio/np.linalg.norm(ratio)
    assert abs(abs(ratio[1]/ratio[0])-1)<.01
    orth=np.array([-q[1].conjugate(),q[0].conjugate()])
    T=flux(bare[1])/sinc;R=-flux(bare[0]-uniform[0])/sinc
    assert abs(T+R-1)<.001 and float(bare[3])<1e-4 and float(uniform[3])<1e-4
    assert abs(T-4*N_SILICA/(N_SILICA+1)**2)<.002
    np.savez_compressed(out/f'bare_0_0_dx{args.grid:g}.npz',upstream=bare[0],transmitted=bare[1],xz=bare[2])
    rows=[dict(kind='bare',width_x_nm=0,width_y_nm=0,grid_nm=args.grid,transmission=T,reflection=R,energy_balance=T+R,
               amplitude_relative_bare=1.,phase_relative_bare_deg=0.,runtime_s=0,final_max_e=float(bare[3]),circular_cross_power=0.,circular_co_power=T)]
    (out/'reference_validation.json').write_text(json.dumps(dict(bare_T=T,bare_R=R,energy_balance=T+R,normalization_end_field=float(uniform[3]),bare_end_field=float(bare[3])),indent=2))
    del solve,epsilon;gc.collect()
    solve,epsilon,_,_=build(args.grid,args.duration,'circular')
    for w,h in shapes:
        tick=time.perf_counter();up,tr,xz,tail=tuple(np.asarray(v) for v in solve(epsilon('pillar',w,h)))
        T=flux(tr)/sinc;R=-flux(up-uniform[0])/sinc;E=tr[0,0,:2].mean(axis=(1,2,3));co=abs(np.vdot(q,E))**2;cross=abs(np.vdot(orth,E))**2
        t=E[0]/be[0]
        row=dict(kind='pillar',width_x_nm=w,width_y_nm=h,grid_nm=args.grid,duration_fs=args.duration,
                 transmission=T,reflection=R,energy_balance=T+R,amplitude_relative_bare=float(abs(t)),phase_relative_bare_deg=float(np.degrees(np.angle(t))),
                 runtime_s=time.perf_counter()-tick,final_max_e=float(tail),circular_cross_power=T*float(cross/(co+cross)),circular_co_power=T*float(co/(co+cross)))
        rows.append(row);np.savez_compressed(out/f'pillar_{w}_{h}_dx{args.grid:g}.npz',upstream=up,transmitted=tr,xz=xz)
        (out/'results.json').write_text(json.dumps(rows,indent=2));print('REFINED_CELL '+json.dumps(row),flush=True)
    print('REFINEMENT_DONE',flush=True)

if __name__=='__main__':main()
