"""Independent Gaussian propagation controls and numerical audit report."""
from pathlib import Path
import json,hashlib
import numpy as np
import audit_whole_lens_efficiency as model
B=Path(__file__).parent;OUT=B/'whole_lens_efficiency'
def beam_width(I,axis):
    energy=I.sum(dtype=np.float64);xmean=(I.sum(axis=0)*axis).sum()/energy
    variance=(I.sum(axis=0)*(axis-xmean)**2).sum()/energy
    return float(2*np.sqrt(variance)),float(xmean)
def main():
    N=512;dx=350e-9;w0=5e-6;axis=(np.arange(N)-(N-1)/2)*dx;x,y=np.meshgrid(axis,axis)
    gaussian=np.exp(-(x*x+y*y)/w0**2);H=model.asm_transfer(N,dx)
    I,a,_,_=model.propagate(gaussian,N,dx,'asm',H);measured,centroid=beam_width(I,a)
    zr=np.pi*w0*w0/model.WL;expected=w0*np.sqrt(1+(model.FOCUS/zr)**2)
    asm_relative=abs(measured/expected-1);assert asm_relative<.005 and abs(centroid)<.001e-6
    focused=gaussian*np.exp(-1j*np.pi*(x*x+y*y)/(model.WL*model.FOCUS))
    I,a,_,_=model.propagate(focused,N,dx,'fresnel');fwidth,_=beam_width(I,a);fexpected=model.WL*model.FOCUS/(np.pi*w0)
    fresnel_relative=abs(fwidth/fexpected-1);assert fresnel_relative<.005
    results=json.loads((OUT/'results.json').read_text());rows=results['channels'];assert len(rows)==12
    by={(r['setting'],r['channel']):r for r in rows};key='cross_main_lobe_efficiency_own_5pct_roi'
    assert all(0<=r[key]<=r['cross_power_scalar_norm_fraction']<=1.0001 for r in rows)
    differences={}
    for ch in ['LCP','RCP']:
        fine=by['ASM_finer_pupil',ch];previous=by['ASM_refined_small_box',ch];large=by['ASM_refined_pupil',ch]
        grid_difference=100*abs(fine[key]-previous[key]);padding_difference=100*abs(previous[key]-large[key])
        assert grid_difference<.1 and padding_difference<.02
        differences[ch]=dict(last_grid_change_percentage_points=grid_difference,padding_change_percentage_points=padding_difference,
                             model_cross_main_lobe_percent=100*fine[key],model_unfiltered_main_lobe_percent=100*fine['unfiltered_main_lobe_efficiency_own_5pct_roi'],
                             original_fresnel_percent=100*by['Fresnel_original',ch][key])
    cpu=json.loads((OUT/'cpu_runtime.json').read_text());assert cpu['allowed_cpu_ids']==[0,1,2,3]
    resource=json.loads((OUT/'resource_feasibility.json').read_text())
    assert resource['layout_sha256']==hashlib.sha256((B/'repaired_layout_2x2_screened/geometry.npz').read_bytes()).hexdigest()
    assert resource['maxwell_memory_lower_bounds'][0]['minimum_E_H_inverse_eps_GiB']>resource['ram_total_GiB']
    verification=dict(status='PASS_OPTICAL_MODEL_AUDIT',whole_device_maxwell_validated=False,cpu_cores=4,
                      gaussian_controls=dict(ASM_width_um=measured*1e6,ASM_expected_width_um=expected*1e6,ASM_relative_error=asm_relative,
                                             Fresnel_width_um=fwidth*1e6,Fresnel_expected_width_um=fexpected*1e6,Fresnel_relative_error=fresnel_relative),
                      channels=differences,
                      interpretation='Checks optical-model numerics only. Numerical variation is not an uncertainty bound on actual device efficiency.')
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    lines=['# Whole-aperture efficiency audit','', '**Status: optical-model calculation checked; whole-device Maxwell efficiency NOT validated.**', '', 'The latest six-repair draft was evaluated with the same isolated-cell Jones coefficients, scalar Fresnel propagation, and angular-spectrum propagation. All runs used four CPU cores.', '', 'Incident denominator is the discrete patterned-cell area: %.4f um^2. Nominal radius-40 um circle area: %.4f um^2. They differ by %.4f%%; no physical illumination or aperture-stop model was changed.'%(resource['cell_area_um2'],resource['nominal_circle_area_um2'],100*(resource['cell_area_um2']/resource['nominal_circle_area_um2']-1)), '', 'Main-lobe efficiency is the intensity in the two highest-energy connected regions above 5% of the channel image peak, divided by incident aperture power. Fixed ideal-reference ROIs are reported separately in results.json. Unfiltered intensity includes both orthogonal polarization components; it is not the same metric as the cross channel.', '', '| Channel | Original Fresnel, cross | Finest ASM, cross | Finest ASM, unfiltered |','|---|---:|---:|---:|']
    for ch,d in differences.items():lines.append(f"| {ch} | {d['original_fresnel_percent']:.3f}% | {d['model_cross_main_lobe_percent']:.3f}% | {d['model_unfiltered_main_lobe_percent']:.3f}% |")
    lines+=['', 'The effective pupil was sampled at 350, 175 and 87.5 nm. Refinement holds each isolated-cell coefficient constant over its pitch cell; it does NOT refine nanopillar geometry or recompute Maxwell scattering. The last refinement changes the cross-lobe metric by at most %.4f percentage points. Doubling the FFT box at 175 nm changes it by at most %.4f percentage points.'%(max(d['last_grid_change_percentage_points'] for d in differences.values()),max(d['padding_change_percentage_points'] for d in differences.values())), '', 'Independent analytic controls: un-lensed Gaussian angular-spectrum spreading and Gaussian focusing by a Fresnel lens both match expected beam widths within 0.5%. Fresnel Parseval normalization and non-increasing ASM scalar spectral norm were checked in every propagation.', '', 'Angular spectrum here is scalar. Evanescent Fourier samples are removed. Its retained scalar intensity norm is not an independent material-transmission or rigorous vector Poynting-flux calculation. The reported main-lobe power uses the paraxial normalization inherited from the effective-pupil model.', '', '## Actual full-device Maxwell feasibility','', 'Host RAM: %.2f GiB; available at start: %.2f GiB. For an 80 x 80 x 3.5 um bounding volume at 12.5 nm, E/H plus one inverse-permittivity float32 value already require %.2f GiB. At 25 nm the same lower bound is %.2f GiB. These estimates exclude working buffers, PML states, additional coefficients, finite-side boundary margins, detector states and compiler overhead.'%(resource['ram_total_GiB'],resource['ram_available_GiB'],resource['maxwell_memory_lower_bounds'][0]['minimum_E_H_inverse_eps_GiB'],resource['maxwell_memory_lower_bounds'][1]['minimum_E_H_inverse_eps_GiB']), '', 'A 50 nm full-device grid would represent the 62.5 nm minimum selected post width with only 1.25 cells. It cannot substitute for a geometry-converged efficiency result, and its 4.67 GiB field-array lower bound still omits runtime memory. No coarse full-device job was launched.', '', '## Remaining evidence gap','', 'Three edge repairs are supported in selected periodic 2x2 neighborhoods; earlier center/middle repairs have pair evidence. This sparse sample is not an aperture-weighted Jones correction and was not generalized to all 41,073 posts. Real material optical constants and all-aperture neighbor scattering remain unresolved. The numerical convergence interval is NOT a physical confidence interval.', '', 'To validate a simulated whole-device efficiency, solve the actual finite aperture with open lateral boundaries on adequately resolved meshes, extract vector near fields and propagate them to the focal plane with a near-to-far/vector angular-spectrum calculation, integrating normal Poynting flux over the stated lobe regions and normalizing by measured incident aperture flux. Keep the fine electromagnetic grid near the posts rather than carrying it through the entire 470 um focal distance. Repeat mesh, temporal and lateral-domain checks. This host does not have the RAM required for the current uniform-grid model.', '', 'Files: results.json, verification.json, resource_feasibility.json, whole_lens_psfs.png. Full-lens Maxwell was not run.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(verification,indent=2))
if __name__=='__main__':main()
