# Completed leakage-reduction iteration

IMPROVED_OPTICAL_MODEL

| Channel | Useful light before | Useful light after | Leakage before | Leakage after |
|---|---:|---:|---:|---:|
| LCP | 56.80% | 57.53% | 23.03% | 22.08% |
| RCP | 48.90% | 49.52% | 23.03% | 22.08% |

The fixed ROI, incident normalization, complete-aperture count, camera sampling and ideal phase targets are unchanged. All improvements above refer to the optical model, not measured chip efficiency.

## Qualification limits

- n(SiNx)=2 and n(silica)=1.46 remain assumed and lossless.
- The baseline library retains its existing mixed-grid validation; this iteration checks new additions only.
- The fine-grid 400 fs duration is not separately doubled. Do not claim fully converged Maxwell response.
- Only pure LCP/RCP inputs at zero imposed tilt; no new noise, LP budget or decoder validation.
- RCP has 289 complete apertures and 72 partial boundary windows; partial spots are excluded from useful ROIs, but remain in the energy denominator and other-cross category.
- Local 80x80 um normalization is a spatial diagnostic; coherent array light cannot be assigned uniquely to individual lenses.
- ROI choice and pixel sampling affect energy values. Grid/FFT convergence and new FDTDX neighbor simulations (steps 3-4) were not run.
- Ideal and actual models share reconstructed layout, assumed material library and omitted package stack; no claim of measured chip efficiency.

Geometry draft: design/effective_chip_pupil.npz plus design/library.json. The axis, library index and rotation arrays specify each post; no fabrication-ready GDS is claimed.
