"""PROVISIONAL coarse-Jones optical check; never promotes a final design."""
from pathlib import Path
import json,gc
import numpy as np
import psutil
import sim_full_chip as chip
from analyse_leakage_search import extract
from finish_leakage_design import propagate
from map_dual_mask import choose
from audit_whole_lens_efficiency import asm_transfer
from chip_energy_metrics import pixel_disk_weights

B=Path(__file__).parent;ROOT=B/'leakage_search_20261015';OUT=ROOT/'provisional_optics';OUT.mkdir(exist_ok=True)

def main():
    assert psutil.Process().cpu_affinity()==[0,1,2,3]
    short={(r['width_nm'],r['length_nm']):r for r in extract(ROOT/'screen400')}
    long=extract(ROOT/'long800');base=json.loads((B/'mapped_dhpsf/results.json').read_text())['library'];old={(r['width_nm'],r['length_nm']) for r in base};add=[]
    for r in long:
        key=(r['width_nm'],r['length_nm']);s=short[key]
        phase=abs(np.degrees(np.angle(complex(r['c_real'],r['c_imag'])/complex(s['c_real'],s['c_imag']))))
        if key not in old and r['energy_pass'] and s['energy_pass'] and abs(r['cross_power']-s['cross_power'])<.005 and phase<2:add.append(r)
    lib=base+add;c=np.array([complex(r['c_real'],r['c_imag']) for r in lib]);a=np.array([complex(r['a_real'],r['a_imag']) for r in lib])
    axis=np.load(chip.OUT/'effective_chip_pupil.npz')['axis_um'];n=len(axis);ids=np.empty((n,n),np.uint8);theta=np.empty((n,n),np.float32)
    for j in range(0,n,128):
        sl=slice(j,j+128);pl=chip.channel_phase(axis,'LCP',sl);pr=chip.channel_phase(axis,'RCP',sl);ii,t=choose(pl.ravel(),pr.ravel(),c);ids[sl]=ii.reshape(pl.shape);theta[sl]=t.reshape(pl.shape)
    cc=c[ids].astype(np.complex64);aa=a[ids].astype(np.complex64);H=asm_transfer(chip.N,chip.PITCH*1e-6)
    f=propagate(aa,H);co=abs(f)**2;cofull=float(co.sum(dtype=np.float64)*chip.PITCH**2);del f,co;gc.collect()
    incident=n*n*chip.PITCH**2;camera_axis=(np.arange(chip.CAM_N)-(chip.CAM_N-1)/2)*chip.PIXEL;metrics=[]
    for ch,hand in [('LCP',1),('RCP',-1)]:
        f=propagate(cc*np.exp(hand*2j*theta),H);I=abs(f)**2;del f;cam=chip.camera_integrate(I);del I;gc.collect()
        rows=json.loads((B/'chip_edge_energy_audit'/f'{ch}_apertures.json').read_text());W=np.zeros(cam.shape)
        for r in rows:
            cx,cy=r['centre_um'];sx=abs(camera_axis-cx)<15;sy=abs(camera_axis-cy)<15
            W[np.ix_(sy,sx)]+=pixel_disk_weights(camera_axis[sx]-cx,camera_axis[sy]-cy,r['ideal_spot_centres_local_um'],4)
        assert W.max()<=1
        metrics.append(dict(channel=ch,useful_cross_fraction=float((cam*W).sum()/incident),co_leakage_fraction=cofull/incident))
    result=dict(status='PROVISIONAL_COARSE_JONES_ONLY',metrics=metrics,new_shapes=[[r['width_nm'],r['length_nm']] for r in add],
                cpu_cores=4,final_design_accepted=False,note='Whole-chip optical diagnostic using coarse-grid additions. Fine-grid checks still control final acceptance.')
    (OUT/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
