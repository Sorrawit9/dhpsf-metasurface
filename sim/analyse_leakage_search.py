"""Extract flux-normalized Jones candidates and screen joint-phase coverage."""
from pathlib import Path
import argparse,json
import numpy as np
import sim_full_chip as chip
from map_dual_mask import choose
from leakage_mapping import choose_penalized

B=Path(__file__).parent;ROOT=B/'leakage_search_20261015'

def jones_from_ratios(tx,ty,bare_transmission):
    return np.sqrt(bare_transmission)*(tx-ty)/2,np.sqrt(bare_transmission)*(tx+ty)/2

def extract(folder):
    path=folder/'results_dx12.5.json'
    if not path.exists():path=folder/'results.json'
    rows=json.loads(path.read_text());cfg=json.loads((folder/'config.json').read_text())
    dx=cfg.get('grid_nm',12.5)
    bare=next(r for r in rows if r['kind']=='bare')
    files=list(folder.glob('bare_0_0_dx*.npz'));assert len(files)==1
    be=np.load(files[0])['transmitted'][0,0,:2].mean(axis=(1,2,3))
    assert abs(abs(be[1]/be[0])-1)<.02
    out=[]
    for r in rows:
        if r['kind']!='pillar':continue
        w,h=r['width_x_nm'],r['width_y_nm'];grid=r['grid_nm']
        files=list(folder.glob(f'pillar_{float(w)}_{float(h)}_dx{grid:g}.npz'))
        if not files:files=list(folder.glob(f'pillar_{w:g}_{h:g}_dx{grid:g}.npz'))
        assert len(files)==1,(w,h,files)
        E=np.load(files[0])['transmitted'][0,0,:2].mean(axis=(1,2,3));tx,ty=E/be
        c,a=jones_from_ratios(tx,ty,bare['transmission']);raw=float(abs(c)**2+abs(a)**2)
        factor=np.sqrt(r['transmission']/raw);c*=factor;a*=factor
        out.append(dict(width_nm=w,length_nm=h,grid_nm=grid,duration_fs=cfg['duration_fs'],
                        c_real=float(c.real),c_imag=float(c.imag),a_real=float(a.real),a_imag=float(a.imag),
                        cross_power=float(abs(c)**2),co_power=float(abs(a)**2),phase_mod_pi_deg=float(np.degrees(np.angle(c)%np.pi)),
                        retardance_deg=float(np.degrees(np.angle(tx/ty))),energy_error=abs(r['energy_balance']-1),
                        cross_flux_agreement=float(abs(abs(c)**2-r['circular_cross_power'])),raw_scalar_norm=raw,
                        amplitude_flux_normalization_factor=float(factor),final_max_e=r['final_max_e'],
                        energy_pass=bool(abs(r['energy_balance']-1)<.005),accepted=False,
                        source=str(files[0]),note='Screening only; longer-duration and grid checks required.'))
    return out

def evaluate(lib,weight=0.):
    g=np.load(chip.OUT/'effective_chip_pupil.npz');axis=g['axis_um'][::8]
    pl=chip.channel_phase(axis,'LCP',slice(None)).ravel();pr=chip.channel_phase(axis,'RCP',slice(None)).ravel()
    c=np.array([complex(r['c_real'],r['c_imag']) for r in lib]);a=np.array([complex(r['a_real'],r['a_imag']) for r in lib])
    ids,theta=choose_penalized(pl,pr,c,a,weight);errors=np.angle(c[ids]*np.exp(2j*theta-1j*pl))
    counts=np.bincount(ids,minlength=len(lib))
    return dict(samples=int(len(ids)),mean_cross_power=float(np.mean(abs(c[ids])**2)),mean_co_power=float(np.mean(abs(a[ids])**2)),
                desired_pupil_mode_overlap_LCP=float(abs(np.mean(c[ids]*np.exp(2j*theta-1j*pl)))**2),
                desired_pupil_mode_overlap_RCP=float(abs(np.mean(c[ids]*np.exp(-2j*theta-1j*pr)))**2),
                phase_RMS_deg=float(np.degrees(np.sqrt(np.mean(errors**2)))),
                usage=[dict(width_nm=r['width_nm'],length_nm=r['length_nm'],fraction=float(n/len(ids))) for r,n in zip(lib,counts)])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,default=ROOT/'screen400');args=parser.parse_args()
    rows=extract(args.folder);baseline=json.loads((B/'mapped_dhpsf/results.json').read_text())['library']
    shapes={(r['width_nm'],r['length_nm']) for r in baseline}
    additions=[r for r in rows if r['energy_pass'] and r['cross_flux_agreement']<.005 and (r['width_nm'],r['length_nm']) not in shapes]
    result=dict(candidates=rows,baseline=evaluate(baseline),screen_expanded=evaluate(baseline+additions),
                accepted_for_final_design=False,assumptions='Original assumed n=2/1.46, lossless at 532nm; this compares the same material model.',
                note='Pupil-domain sample screening, not a whole-chip PSF or focusing-efficiency validation.')
    (ROOT/'screen_analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
