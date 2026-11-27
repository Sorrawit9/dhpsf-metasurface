"""Cheap pupil-domain tradeoff screen; not an optical-efficiency result."""
from pathlib import Path
import json
import numpy as np
import sim_full_chip as chip
from leakage_mapping import choose_penalized

B=Path(__file__).parent;ROOT=B/'leakage_search_20261015'

def main():
    source=ROOT/'validated_library.json';lib=json.loads(source.read_text())['library']
    c=np.array([complex(r['c_real'],r['c_imag']) for r in lib]);a=np.array([complex(r['a_real'],r['a_imag']) for r in lib])
    axis=np.load(chip.OUT/'effective_chip_pupil.npz')['axis_um'][::8];pl=chip.channel_phase(axis,'LCP',slice(None)).ravel();pr=chip.channel_phase(axis,'RCP',slice(None)).ravel();rows=[]
    for w in [0.,.5,1.,2.]:
        ids,t=choose_penalized(pl,pr,c,a,w);el=c[ids]*np.exp(2j*t-1j*pl);er=c[ids]*np.exp(-2j*t-1j*pr)
        rows.append(dict(weight=w,co_pupil_fraction=float(np.mean(abs(a[ids])**2)),cross_pupil_fraction=float(np.mean(abs(c[ids])**2)),
                         mode_overlap_LCP=float(abs(np.mean(el))**2),mode_overlap_RCP=float(abs(np.mean(er))**2),
                         phase_RMS_deg=float(np.degrees(np.sqrt(np.mean(np.angle(el)**2))))))
    feasible=[r for r in rows if r['phase_RMS_deg']<=12]
    winner=max(feasible,key=lambda r:min(r['mode_overlap_LCP'],r['mode_overlap_RCP']))
    result=dict(rows=rows,screened_weight=winner['weight'],phase_RMS_screen_limit_deg=12.,
                note='Screening only. A chosen weight must pass whole-chip fixed-ROI energy and PSF-shape checks. No FDTD or material data are changed.')
    (ROOT/'mapping_screen.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
