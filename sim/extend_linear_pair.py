"""Extend one ringing linear-source run; preserve the original 800 fs data."""
from pathlib import Path
import json
import time
import numpy as np
from loguru import logger
from run_unitcell import build,flux

BASE=Path(__file__).parent
FOLDER=BASE/'phase_expansion'
logger.remove()
grid=12.5; duration=2200.;w=250.;h=137.5
rows=json.loads((FOLDER/'results_dx12.5.json').read_text())
previous=next(r for r in rows if r['width_x_nm']==w and r['width_y_nm']==h)
solve,eps,_,_=build(grid,80,'x')
uniform=tuple(np.asarray(v) for v in solve(eps('homogeneous')))
sinc=flux(uniform[0])
bare=np.load(FOLDER/'bare_0_0_dx12.5.npz')['transmitted']
solve,eps,_,_=build(grid,duration,'x')
tick=time.perf_counter()
up,trans,xz,tail=tuple(np.asarray(v) for v in solve(eps('pillar',w,h)))
T=flux(trans)/sinc;R=-flux(up-uniform[0])/sinc
t=complex(trans[0,0,0].mean()/bare[0,0,0].mean())
row=dict(kind='pillar',width_x_nm=w,width_y_nm=h,grid_nm=grid,duration_fs=duration,
         transmission=T,reflection=R,energy_balance=T+R,
         phase_relative_bare_deg=float(np.angle(t,deg=True)),amplitude_relative_bare=float(abs(t)),
         runtime_s=time.perf_counter()-tick,final_max_e=float(tail),
         phase_drift_from_800fs_deg=float(np.rad2deg(np.angle(t*np.exp(-1j*np.deg2rad(previous['phase_relative_bare_deg']))))),
         previous_800fs=previous)
(FOLDER/'validated_pairs.json').write_text(json.dumps([row],indent=2),encoding='utf-8')
np.savez_compressed(FOLDER/'extended_250_137.5_dx12.5.npz',upstream=up,transmitted=trans,xz=xz)
print(json.dumps(row,indent=2),flush=True)
