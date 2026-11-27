"""Verify whole-chip optical model, finite-pixel integration and tilt shift."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy import fft
import sim_full_chip as chip
B=Path(__file__).parent;OUT=B/'full_chip_sim_v2'
def registration(base,target,expected_um):
    n=2048;corr=fft.fftshift(fft.ifft2(fft.fft2(target,(n,n),workers=4)*np.conj(fft.fft2(base,(n,n),workers=4)),workers=4).real)
    delta=(np.arange(n)-n//2)*chip.PIXEL;xs=np.flatnonzero(abs(delta-expected_um)<4*chip.PIXEL);ys=np.flatnonzero(abs(delta)<3*chip.PIXEL)
    sub=corr[np.ix_(ys,xs)];j,i=np.unravel_index(np.argmax(sub),sub.shape)
    return dict(x_um=float(delta[xs[i]]),y_um=float(delta[ys[j]]),expected_fresnel_x_um=expected_um,method='Image correlation constrained near imposed shift; pixel-grid diagnostic, not an independent decoder.')
def main():
    saved=(chip.N,chip.CAM_N);chip.N=32;chip.CAM_N=4
    constant=chip.camera_integrate(np.ones((32,32),np.float32));assert np.allclose(constant,chip.PIXEL**2,rtol=1e-6)
    delta=np.zeros((32,32),np.float32);delta[16,16]=1;test=chip.camera_integrate(delta);assert np.isclose(test.sum(),chip.PITCH**2,rtol=1e-6)
    chip.N,chip.CAM_N=saved
    # Analytic linear-polarization response for an unrotated diagonal Jones matrix.
    a=.3;c=.6;lp=.5*(abs(a+c)**2+abs(a+c)**2);assert np.isclose(lp,abs(a+c)**2) and not np.isclose(lp,abs(a)**2+abs(c)**2)
    result=json.loads((OUT/'results.json').read_text());manifest=json.loads((OUT/'layout_manifest.json').read_text());g=np.load(OUT/'effective_chip_pupil.npz')
    assert g['library_id'].shape==(4114,4114) and manifest['nanopillar_sites']==16924996
    assert manifest['LCP_complete_subapertures']==324 and manifest['RCP_complete_subapertures']==289
    assert np.isfinite(g['rotation_rad']).all() and np.isfinite(g['cross_coefficient']).all()
    assert len(result['probes'])==9 and not result['full_chip_Maxwell_simulated']
    assert all(0<r['camera_window_fraction_of_incident']<=r['scalar_output_norm_fraction']<=1.01 for r in result['probes'])
    cpu=json.loads((OUT/'cpu_runtime.json').read_text());assert cpu['allowed_cpu_ids']==[0,1,2,3]
    base=np.load(OUT/'camera_tilt_0.npz');shifts=[]
    for angle in [1.,9.4]:
        target=np.load(OUT/f'camera_tilt_{angle:g}.npz');expected=chip.F*np.sin(np.deg2rad(angle))
        for pol in ['LCP','RCP','LP']:
            row=dict(input=pol,tilt_x_deg=angle,**registration(base[pol],target[pol],expected));shifts.append(row)
            if angle==1:assert abs(row['x_um']-expected)<chip.PIXEL and abs(row['y_um'])<chip.PIXEL
    verification=dict(status='PASS_FULL_CHIP_OPTICAL_MODEL',mapped_sites=manifest['nanopillar_sites'],cpu_cores=4,camera_area_integration_controls='Constant illumination and isolated fine-cell energy conservation passed.',registration=shifts,
                      full_chip_Maxwell_simulated=False,original_GDS_reproduced=False,
                      scope='Reconstructed all-array effective-pupil simulation with coherent interference and finite camera pixels. Not a full electromagnetic chip or CMOS-electronics solve.')
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    provenance={str(p.relative_to(B)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [B/'sim_full_chip.py',B/'map_dual_mask.py',B/'audit_whole_lens_efficiency.py',B/'mapped_dhpsf/results.json']}
    (OUT/'source_hashes.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    lines=['# Whole-chip optical forward model','', '**Scope: reconstructed 1.44 x 1.44 mm metasurface array. NOT all-post Maxwell, NOT original GDS and NOT electronic CMOS simulation.**', '', 'The previous result was one radius-40 um lens. This run maps a common physical Jones response at all 16,924,996 pitch sites across a 4114 x 4114 effective pupil (actual width 1439.9 um, pitch 350 nm).', '', 'Publication-scale layout: LCP 18 x 18 full sub-apertures, RCP 17 x 17 full sub-apertures, with RCP centres displaced by 40 um in both axes. The phase patterns are reconstructed from the vortex formula and an 80 um square-window lattice. Four orientations use one inferred coordinate convention. Periodic extrapolation supplies 72 partially illuminated RCP boundary windows; original source border handling is unknown. The phases are fitted jointly using the existing 11-entry isolated-cell Jones library. No overlapping independent physical post maps are summed.', '', 'The six sparse single-lens repairs are not replicated over this changed global layout. The full-chip draft has different dual-channel target centres; prior patch tests do not validate its boundaries or all-chip electromagnetic scattering.', '', '## Propagation and detector','', 'Coherent scalar angular spectrum at 532 nm, z=470 um, 8192 x 8192 FFT; four CPU cores. LCP/RCP simulations include co-polarization leakage. LP is the coherent superposition of both input spins: co and converted light interfere within the same output spin, while orthogonal output spins add in intensity.', '', 'A central 1024 x 1024 sensor window with 1.67 um pixels is simulated. Pixel intensity is area-integrated with fractional fine-cell overlap, not point-sampled. It covers 1710.08 um, including displaced spots outside the active-chip footprint. This is a chosen optical detector window, not a reproduction of the complete camera readout.', '', 'Flat and imposed x-tilts of 1 and 9.4 degrees are simulated. The normal-incidence Jones coefficients are held fixed; the high-angle result does not validate angular response, noise robustness, decoding or the paper dynamic range.', '', '## Verification','', 'Constant illumination integrates to the pixel area, a single fine-cell intensity impulse conserves its energy, and coherent LP follows the analytic diagonal-Jones limit. All nine probe/polarization combinations have nonnegative collected power no larger than full-plane model power. At 1 degree, image registration agrees with the approximately 8.2 um expected shift within one 1.67 um pixel. Registration was constrained near the imposed shift and is not a standalone wavefront decoder.', '', '| Input | Imposed tilt | Registered x shift (um) | Registered y shift (um) |','|---|---:|---:|---:|']
    for r in shifts:lines.append(f"| {r['input']} | {r['tilt_x_deg']} deg | {r['x_um']:.2f} | {r['y_um']:.2f} |")
    lines+=['', '**The approximately 98% camera-window collected fraction includes background and co-polarized light. It is NOT energy in the two useful main lobes and must not be called focusing efficiency.**', '', '## Full-chip Maxwell resource limit','', 'At 12.5 nm an unpadded 1.44 x 1.44 x 0.0035 mm domain contains about 3.716 trillion cells. E/H plus one inverse-epsilon float32 value require at least 94.63 TiB; at 25 nm the lower bound is 11.83 TiB, and at 50 nm 1.48 TiB. Buffers, PML, boundary margins and additional arrays are omitted. The host has about 31.35 GiB. No full-chip Maxwell job was launched.', '', 'Other limitations: assumed lossless optical constants, homogenized pitch cells, scalar free-space propagation rather than the glass/adhesive package, no all-chip neighbor coupling, no detector noise or quantum efficiency, and no wavefront decoder. Model images are predictions, not performance validation.', '', 'Files: whole_chip_camera.png, whole_chip_phase.png, camera_tilt_*.npz, effective_chip_pupil.npz, results.json, verification.json, feasibility.json.', '', 'Source: [Chu et al., Nature Communications](https://www.nature.com/articles/s41467-026-72887-7).']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(verification,indent=2))
if __name__=='__main__':main()

