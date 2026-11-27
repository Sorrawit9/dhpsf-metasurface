"""Compare zeroth-order modal powers against full-plane DFT Poynting flux."""
from pathlib import Path
import json
import numpy as np
from full_jones_metrics import flux

B=Path(__file__).parent;OUT=B/'yee_validation_20261016/dx125'

def main():
    checks=[]
    for duration in [400,800,1600]:
        for k,pol in enumerate(['x','y']):
            ref=np.load(OUT/f'reference_{pol}.npz');raw=np.load(OUT/f'100x225/{pol}_{duration}.npz')
            T=flux(raw['transmitted'])/float(ref['incident_flux'])
            R=-flux(raw['upstream']-ref['upstream'])/float(ref['incident_flux'])
            tm=float(ref['bare_T'])*abs(raw['transmitted'][0,0,k].mean()/complex(ref['bare_e']))**2
            rm=abs((raw['upstream'][0,0,k]-ref['upstream'][0,0,k]).mean()/ref['upstream'][0,0,k].mean())**2
            checks.append(dict(axis=pol,duration_fs=duration,T_flux=T,R_flux=R,T_mode=float(tm),R_mode=float(rm),
                T_difference=float(tm-T),R_difference=float(rm-R),mode_energy_error=float(tm+rm-1)))
    refc=np.load(B/'material_index_20261015/long800/reference.npz')
    raw=np.load(OUT/'100x225/circular_800.npz');circular=[]
    for k,pol in enumerate(['x','y']):
        ref=np.load(OUT/f'reference_{pol}.npz')
        ratio=refc['upstream'][0,0,k].mean()/ref['upstream'][0,0,k].mean()
        tm=float(ref['bare_T'])*abs(raw['transmitted'][0,0,k].mean()/(complex(ref['bare_e'])*ratio))**2
        rm=abs((raw['upstream'][0,0,k]-refc['upstream'][0,0,k]).mean()/refc['upstream'][0,0,k].mean())**2
        row=next(r for r in checks if r['axis']==pol and r['duration_fs']==800)
        circular.append(dict(axis=pol,T_mode=float(tm),R_mode=float(rm),T_difference_from_linear=float(tm-row['T_mode']),
            R_difference_from_linear=float(rm-row['R_mode'])))
    result=dict(linear=checks,circular_comparison=circular,
        scope='Only the zeroth diffraction order propagates for pitch350 nm, wavelength532 nm, silica n1.46; residual finite-time fields may still affect both estimates.')
    (OUT/'mode_flux_comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
