# Whole-aperture efficiency audit

**Status: optical-model calculation checked; whole-device Maxwell efficiency NOT validated.**

The latest six-repair draft was evaluated with the same isolated-cell Jones coefficients, scalar Fresnel propagation, and angular-spectrum propagation. All runs used four CPU cores.

Incident denominator is the discrete patterned-cell area: 5031.4425 um^2. Nominal radius-40 um circle area: 5026.5482 um^2. They differ by 0.0974%; no physical illumination or aperture-stop model was changed.

Main-lobe efficiency is the intensity in the two highest-energy connected regions above 5% of the channel image peak, divided by incident aperture power. Fixed ideal-reference ROIs are reported separately in results.json. Unfiltered intensity includes both orthogonal polarization components; it is not the same metric as the cross channel.

| Channel | Original Fresnel, cross | Finest ASM, cross | Finest ASM, unfiltered |
|---|---:|---:|---:|
| LCP | 60.171% | 59.844% | 60.308% |
| RCP | 59.880% | 59.463% | 59.670% |

The effective pupil was sampled at 350, 175 and 87.5 nm. Refinement holds each isolated-cell coefficient constant over its pitch cell; it does NOT refine nanopillar geometry or recompute Maxwell scattering. The last refinement changes the cross-lobe metric by at most 0.0555 percentage points. Doubling the FFT box at 175 nm changes it by at most 0.0048 percentage points.

Independent analytic controls: un-lensed Gaussian angular-spectrum spreading and Gaussian focusing by a Fresnel lens both match expected beam widths within 0.5%. Fresnel Parseval normalization and non-increasing ASM scalar spectral norm were checked in every propagation.

Angular spectrum here is scalar. Evanescent Fourier samples are removed. Its retained scalar intensity norm is not an independent material-transmission or rigorous vector Poynting-flux calculation. The reported main-lobe power uses the paraxial normalization inherited from the effective-pupil model.

## Actual full-device Maxwell feasibility

Host RAM: 31.35 GiB; available at start: 9.64 GiB. For an 80 x 80 x 3.5 um bounding volume at 12.5 nm, E/H plus one inverse-permittivity float32 value already require 299.07 GiB. At 25 nm the same lower bound is 37.38 GiB. These estimates exclude working buffers, PML states, additional coefficients, finite-side boundary margins, detector states and compiler overhead.

A 50 nm full-device grid would represent the 62.5 nm minimum selected post width with only 1.25 cells. It cannot substitute for a geometry-converged efficiency result, and its 4.67 GiB field-array lower bound still omits runtime memory. No coarse full-device job was launched.

## Remaining evidence gap

Three edge repairs are supported in selected periodic 2x2 neighborhoods; earlier center/middle repairs have pair evidence. This sparse sample is not an aperture-weighted Jones correction and was not generalized to all 41,073 posts. Real material optical constants and all-aperture neighbor scattering remain unresolved. The numerical convergence interval is NOT a physical confidence interval.

To validate a simulated whole-device efficiency, solve the actual finite aperture with open lateral boundaries on adequately resolved meshes, extract vector near fields and propagate them to the focal plane with a near-to-far/vector angular-spectrum calculation, integrating normal Poynting flux over the stated lobe regions and normalizing by measured incident aperture flux. Keep the fine electromagnetic grid near the posts rather than carrying it through the entire 470 um focal distance. Repeat mesh, temporal and lateral-domain checks. This host does not have the RAM required for the current uniform-grid model.

Files: results.json, verification.json, resource_feasibility.json, whole_lens_psfs.png. Full-lens Maxwell was not run.
