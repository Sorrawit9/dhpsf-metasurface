# Steps 1-2: edge PSFs and defined scalar energy accounting

Completed 613 complete apertures, four CPU cores. Registration flags: 0. Original physical geometry is unchanged.

## Definition

- primary_ROI: Union of two 4 um radius disks centred on ideal-reference fitted spot positions; fixed for the actual image.
- other_radii_um: [3, 5]
- pixel_assignment: 32x32 area fractions within each 1.67 um camera pixel, assuming uniform intensity within that pixel.
- normalization: Incident scalar norm: actual model chip area 4114^2*(0.35 um)^2; NOT Maxwell Poynting flux.
- useful: Converted-polarization intensity inside complete-aperture spot ROIs.
- other_cross: Converted intensity elsewhere in the full FFT plane; includes sidelobes, background, partial edge spots and light outside camera.
- co_leakage: Orthogonal co-polarized scalar intensity over the full FFT plane; including any inside spot ROIs.
- remainder: Unaccounted scalar norm, not an independently measured material absorption.

## Whole-chip energy / primary 4 um radius disks

| Input | Useful converted | Other converted | Co leakage | Unaccounted scalar norm | Ideal useful ROI fraction |
|---|---:|---:|---:|---:|---:|
| LCP | 56.80% | 18.70% | 23.03% | 1.48% | 76.80% |
| RCP | 48.90% | 26.59% | 23.03% | 1.48% | 66.03% |

## Centre versus perimeter

| Input | Region | Count | Median absolute differential rotation | Median template RMSE / peak | Median useful / nominal 80 um cell | Median useful / ideal ROI energy |
|---|---|---:|---:|---:|---:|---:|
| LCP | centre | 16 | 0.094 deg | 0.0020 | 56.75% | 73.94% |
| LCP | perimeter | 68 | 0.094 deg | 0.0018 | 56.60% | 73.93% |
| LCP | corner | 4 | 0.099 deg | 0.0016 | 56.33% | 73.93% |
| RCP | centre | 25 | 0.064 deg | 0.0017 | 53.74% | 74.29% |
| RCP | perimeter | 64 | 0.053 deg | 0.0017 | 54.11% | 74.28% |
| RCP | corner | 4 | 0.065 deg | 0.0016 | 54.04% | 74.28% |

## ROI sensitivity (not a grid convergence test)

| Input | Radius | Useful converted / whole-chip incident |
|---|---:|---:|
| LCP | 3 um | 46.72% |
| LCP | 4 um | 56.80% |
| LCP | 5 um | 61.60% |
| RCP | 3 um | 40.07% |
| RCP | 4 um | 48.90% |
| RCP | 5 um | 53.46% |

## Limits

- Only pure LCP/RCP inputs at zero imposed tilt; no new noise, LP budget or decoder validation.
- RCP has 289 complete apertures and 72 partial boundary windows; partial spots are excluded from useful ROIs, but remain in the energy denominator and other-cross category.
- Local 80x80 um normalization is a spatial diagnostic; coherent array light cannot be assigned uniquely to individual lenses.
- ROI choice and pixel sampling affect energy values. Grid/FFT convergence and new FDTDX neighbor simulations (steps 3-4) were not run.
- Ideal and actual models share reconstructed layout, assumed material library and omitted package stack; no claim of measured chip efficiency.

Elapsed: 82.0 s. Peak process working set: 0.17 GiB. Timing covers computation before final plot/report rendering.
