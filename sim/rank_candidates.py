from pathlib import Path
import json
import sys
import numpy as np

BASE=Path(__file__).parent

def paired_results(folder):
    path=folder/'results_dx12.5.json'
    if not path.exists(): return []
    rows=json.loads(path.read_text())
    bare=next(r for r in rows if r['kind']=='bare')
    byshape={(r['width_x_nm'],r['width_y_nm']):r for r in rows if r['kind']=='pillar'}
    result=[]
    for (w,h),x in byshape.items():
        if w>=h or (h,w) not in byshape:continue
        y=byshape[h,w]
        def t(r):return r['amplitude_relative_bare']*np.exp(1j*np.deg2rad(r['phase_relative_bare_deg']))
        cross=float(bare['transmission']*abs(t(x)-t(y))**2/4)
        co=float(bare['transmission']*abs(t(x)+t(y))**2/4)
        energy=max(abs(x['energy_balance']-1),abs(y['energy_balance']-1))
        result.append(dict(width_nm=w,length_nm=h,grid_nm=x['grid_nm'],
                           cross_power=cross,co_power=co,
                           retardance_deg=float(np.angle(t(y)/t(x),deg=True)),
                           phase_x_deg=x['phase_relative_bare_deg'],phase_y_deg=y['phase_relative_bare_deg'],
                           transmission_x=x['transmission'],transmission_y=y['transmission'],
                           energy_error=energy,passes_energy=bool(energy<.005),
                           final_max_e=max(x.get('final_max_e',0),y.get('final_max_e',0)),
                           source_folder=str(folder)))
    return result

if __name__=='__main__':
    folders=[Path(p) for p in sys.argv[1:]] or [BASE/'candidate',BASE/'search_round2']
    results=[r for p in folders for r in paired_results(p)]
    results.sort(key=lambda r:(r['passes_energy'],r['cross_power']),reverse=True)
    (BASE/'ranked_candidates.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))
