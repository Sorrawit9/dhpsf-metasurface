# Whole-chip optical forward model

**Scope: reconstructed 1.44 x 1.44 mm metasurface array. NOT all-post Maxwell, NOT original GDS and NOT electronic CMOS simulation.**

The previous result was one radius-40 um lens. This run maps a common physical Jones response at all 16,924,996 pitch sites across a 4114 x 4114 effective pupil (actual width 1439.9 um, pitch 350 nm).

Publication-scale layout: LCP 18 x 18 full sub-apertures, RCP 17 x 17 full sub-apertures, with RCP centres displaced by 40 um in both axes. The phase patterns are reconstructed from the vortex formula and an 80 um square-window lattice. Four orientations use one inferred coordinate convention. Periodic extrapolation supplies 72 partially illuminated RCP boundary windows; original source border handling is unknown. The phases are fitted jointly using the existing 11-entry isolated-cell Jones library. No overlapping independent physical post maps are summed.

The six sparse single-lens repairs are not replicated over this changed global layout. The full-chip draft has different dual-channel target centres; prior patch tests do not validate its boundaries or all-chip electromagnetic scattering.

## Propagation and detector

Coherent scalar angular spectrum at 532 nm, z=470 um, 8192 x 8192 FFT; four CPU cores. LCP/RCP simulations include co-polarization leakage. LP is the coherent superposition of both input spins: co and converted light interfere within the same output spin, while orthogonal output spins add in intensity.

A central 1024 x 1024 sensor window with 1.67 um pixels is simulated. Pixel intensity is area-integrated with fractional fine-cell overlap, not point-sampled. It covers 1710.08 um, including displaced spots outside the active-chip footprint. This is a chosen optical detector window, not a reproduction of the complete camera readout.

Flat and imposed x-tilts of 1 and 9.4 degrees are simulated. The normal-incidence Jones coefficients are held fixed; the high-angle result does not validate angular response, noise robustness, decoding or the paper dynamic range.

## Verification

Constant illumination integrates to the pixel area, a single fine-cell intensity impulse conserves its energy, and coherent LP follows the analytic diagonal-Jones limit. All nine probe/polarization combinations have nonnegative collected power no larger than full-plane model power. At 1 degree, image registration agrees with the approximately 8.2 um expected shift within one 1.67 um pixel. Registration was constrained near the imposed shift and is not a standalone wavefront decoder.

| Input | Imposed tilt | Registered x shift (um) | Registered y shift (um) |
|---|---:|---:|---:|
| LCP | 1.0 deg | 8.35 | 0.00 |
| RCP | 1.0 deg | 8.35 | 0.00 |
| LP | 1.0 deg | 8.35 | 0.00 |
| LCP | 9.4 deg | 78.49 | 0.00 |
| RCP | 9.4 deg | 78.49 | 0.00 |
| LP | 9.4 deg | 78.49 | 0.00 |

**The approximately 98% camera-window collected fraction includes background and co-polarized light. It is NOT energy in the two useful main lobes and must not be called focusing efficiency.**

## Full-chip Maxwell resource limit

At 12.5 nm an unpadded 1.44 x 1.44 x 0.0035 mm domain contains about 3.716 trillion cells. E/H plus one inverse-epsilon float32 value require at least 94.63 TiB; at 25 nm the lower bound is 11.83 TiB, and at 50 nm 1.48 TiB. Buffers, PML, boundary margins and additional arrays are omitted. The host has about 31.35 GiB. No full-chip Maxwell job was launched.

Other limitations: assumed lossless optical constants, homogenized pitch cells, scalar free-space propagation rather than the glass/adhesive package, no all-chip neighbor coupling, no detector noise or quantum efficiency, and no wavefront decoder. Model images are predictions, not performance validation.

Files: whole_chip_camera.png, whole_chip_phase.png, camera_tilt_*.npz, effective_chip_pupil.npz, results.json, verification.json, feasibility.json.

Source: [Chu et al., Nature Communications](https://www.nature.com/articles/s41467-026-72887-7).

## Revision v2: phase reference and fair comparison

The original array implementation evaluated the vortex product in rotated coordinates but omitted the N*orientation phase. Its targets differed from the publication Eq.1 by a per-aperture constant, up to 135 degrees for the used orientations. This has been corrected. A regression using the direct complex vortex product over two spatial grids now agrees within 1.2e-7 radians. The original run and source snapshot remain in ../full_chip_sim/.

The added phase_vs_camera_basic_unit.png uses a 160 x 160 um window for both channels. The top row is target phase (radians, comparable to Fig.1d/e); the bottom row is simulated camera intensity with red/blue false colors. Comparing the phase spirals with camera dots is comparing different quantities. The color choices and zoom do not change calculated physics. Exact agreement with the paper remains unverified because original GDS/Jones data and package details are missing.
