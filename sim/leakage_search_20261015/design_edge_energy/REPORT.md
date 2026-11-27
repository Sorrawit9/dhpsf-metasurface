# Steps 1-2: edge PSFs and defined scalar energy accounting

Completed 613 complete apertures, four CPU cores. Registration flags: 0. This audit does not alter its input geometry.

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
| LCP | 58.68% | 20.19% | 19.67% | 1.47% | 76.80% |
| RCP | 50.49% | 28.38% | 19.67% | 1.47% | 66.03% |

## Centre versus perimeter

| Input | Region | Count | Median absolute differential rotation | Median template RMSE / peak | Median useful / nominal 80 um cell | Median useful / ideal ROI energy |
|---|---|---:|---:|---:|---:|---:|
| LCP | centre | 16 | 0.084 deg | 0.0020 | 58.60% | 76.37% |
| LCP | perimeter | 68 | 0.092 deg | 0.0018 | 58.44% | 76.36% |
| LCP | corner | 4 | 0.078 deg | 0.0016 | 58.18% | 76.35% |
| RCP | centre | 25 | 0.034 deg | 0.0020 | 55.44% | 76.65% |
| RCP | perimeter | 64 | 0.044 deg | 0.0021 | 55.83% | 76.63% |
| RCP | corner | 4 | 0.038 deg | 0.0020 | 55.76% | 76.63% |

## ROI sensitivity (not a grid convergence test)

| Input | Radius | Useful converted / whole-chip incident |
|---|---:|---:|
| LCP | 3 um | 48.28% |
| LCP | 4 um | 58.68% |
| LCP | 5 um | 63.64% |
| RCP | 3 um | 41.38% |
| RCP | 4 um | 50.49% |
| RCP | 5 um | 55.19% |

## Limits

- Only pure LCP/RCP inputs at zero imposed tilt; no new noise, LP budget or decoder validation.
- RCP has 289 complete apertures and 72 partial boundary windows; partial spots are excluded from useful ROIs, but remain in the energy denominator and other-cross category.
- Local 80x80 um normalization is a spatial diagnostic; coherent array light cannot be assigned uniquely to individual lenses.
- ROI choice and pixel sampling affect energy values. Grid/FFT convergence and new FDTDX neighbor simulations (steps 3-4) were not run.
- Ideal and actual models share reconstructed layout, assumed material library and omitted package stack; no claim of measured chip efficiency.

Elapsed: 100.5 s. Peak process working set: 3.41 GiB. Timing covers computation before final plot/report rendering.
