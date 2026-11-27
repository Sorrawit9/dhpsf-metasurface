# Differential non-Gaussian PSF-template audit

This audit fits the actual model camera images to the ideal scalar PSF from the same reconstructed array aperture, with finite pixel integration. It does not assume a Gaussian spot shape. Original geometry and simulated camera images are unchanged. Four CPU cores were enforced.

Independent analytic non-Gaussian controls: 6 cases, maximum angular error 0.01436 degrees. These controls use independent 8-point pixel quadrature; the registration uses bilinear fine-grid resampling and exact overlap weights.

Reintegrating cached fine intensities reproduces original camera pixels to 1.17e-07 relative to the peak. Each ideal-template identity control has rotation and shift below 0.01 degrees/um.

| Channel | Central apertures | Median absolute differential rotation | 95th percentile | Max |
|---|---:|---:|---:|---:|
| LCP | 16 | 0.0942 deg | 0.1448 deg | 0.1463 deg |
| RCP | 25 | 0.0643 deg | 0.0824 deg | 0.0848 deg |

## Representative vertical pairs

| Channel | Nominal Gaussian offset | Ideal Gaussian offset | Template rotation | RMSE before | RMSE after |
|---|---:|---:|---:|---:|---:|
| LCP | 0.9607 deg | 0.8322 deg | 0.0552 deg | 0.0022 | 0.0022 |
| RCP | 0.3535 deg | 0.4365 deg | -0.0826 deg | 0.0019 | 0.0019 |

## Meaning and next action

Rigid rotation is the best-fit image-domain difference from that same aperture in the ideal reconstructed full-chip array. Zero is defined relative to this template; it does not establish zero physical aberration or reproduce the paper chip.

Read rotation together with residual shape error. A small rigid differential rotation does not imply identical PSFs or focusing efficiency. Common errors in the ideal and library models cancel. Do not use a one-degree nominal Gaussian offset as a one-degree physical post correction.

Before geometry optimization, extend this differential check to edge apertures, test sample/FFT convergence of the residual observable, and quantify library phase/amplitude error versus the desired joint-channel pupil. Include package propagation once its parameters are established.

- Only 41 central complete apertures with cached fine fields, not the whole 613-aperture population.
- Ideal and library models share reconstructed layout, scalar propagation and omitted package stack.
- Registration allows intensity scale, background and translation; fitted rotation is not a pillar-rotation correction or wavefront tilt.
- Synthetic controls are noiseless; no noise, raw experimental PSF or wavefront decoder is validated.
