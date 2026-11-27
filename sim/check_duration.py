"""Repeat the promising circular-source case with a longer integration window.

The homogeneous incident pulse is integrated for 80 fs (fully cleared). Reuse
the bare-interface normalization from the identical 800 fs scene and source.
Pulse-mode DFT sums do not depend on the total requested simulation duration.
"""
import json
from pathlib import Path
import time
import argparse
import numpy as np
from loguru import logger
from run_unitcell import build,flux

ROOT=Path(__file__).parent
logger.remove()
parser=argparse.ArgumentParser()
parser.add_argument('--folder',default='direct_circular')
parser.add_argument('--width',type=float,default=112.5)
parser.add_argument('--length',type=float,default=262.5)
parser.add_argument('--grid',type=float,default=12.5)
parser.add_argument('--long',type=float,default=1400)
parser.add_argument('--name',default='duration_validation')
args=parser.parse_args()
reference=json.loads((ROOT/args.folder/'results.json').read_text())
short_config=json.loads((ROOT/args.folder/'config.json').read_text())
previous=next(r for r in reference if r['width_x_nm']==args.width and r['width_y_nm']==args.length)
solve,eps,_,_=build(args.grid,80,'circular')
uniform=tuple(np.asarray(v) for v in solve(eps('homogeneous')))
inc=uniform[0][0,0,:2].mean(axis=(1,2,3))
q=inc/np.linalg.norm(inc)
orth=np.array([-q[1].conjugate(),q[0].conjugate()])
sinc=flux(uniform[0])
solve,eps,_,_=build(args.grid,args.long,'circular')
tick=time.perf_counter()
up,trans,xz,tail=tuple(np.asarray(v) for v in solve(eps('pillar',args.width,args.length)))
T=flux(trans)/sinc
R=-flux(up-uniform[0])/sinc
out=trans[0,0,:2].mean(axis=(1,2,3))
co=abs(np.vdot(q,out))**2;cross=abs(np.vdot(orth,out))**2
cx=T*float(cross/(co+cross))
result=dict(width_x_nm=args.width,width_y_nm=args.length,grid_nm=args.grid,
            short_duration_fs=short_config['duration_fs'],long_duration_fs=args.long,
            short_cross_power=previous['circular_cross_power'],
            long_cross_power=cx,
            change_percentage_points=100*(cx-previous['circular_cross_power']),
            transmission=T,reflection=R,energy_balance=T+R,final_max_e=float(tail),
            runtime_s=time.perf_counter()-tick,
            passes_energy=bool(abs(T+R-1)<.005),
            passes_duration=bool(abs(cx-previous['circular_cross_power'])<.005),
            reference_note='80 fs homogeneous incident pulse; pulse-mode DFT; same source and grid.')
(ROOT/f'{args.name}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
np.savez_compressed(ROOT/f'{args.name}.npz',upstream=up,transmitted=trans,xz=xz)
print(json.dumps(result,indent=2),flush=True)
