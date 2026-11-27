# DH-PSF n22 material-index sensitivity

n=2.20 nominal and n=2.25 perturbed at 532 nm on the same physical layout.
Local unit-cell Jones matrices propagated by scalar ASM at 470 µm with 1.67 µm camera pixels.
A uses nominal images and reference. B uses perturbed images and nominal reference.
C uses the exact B images and a perturbed reference.

Jones time/energy gates rejected nominal IDs [] and perturbed IDs [].
All used matrices passed the coarse-grid time and energy gates.

| Wavefront | Input → readout | A RMS nm | B RMS nm | C RMS nm | B−C nm | C−A nm | Gain A/B/C | Failed fits A/B/C |
|---|---|---:|---:|---:|---:|---:|---|---|
| flat_control | LCP → LCP | 0.0000 | 6.3098 | 0.0000 | 6.3098 | 0.0000 | —/—/— | 0/0/0 |
| flat_control | LP → LCP | 0.0000 | 25.3561 | 0.0000 | 25.3561 | 0.0000 | —/—/— | 0/0/0 |
| flat_control | LP → RCP | 0.0000 | 18.1480 | 0.0000 | 18.1480 | 0.0000 | —/—/— | 0/0/0 |
| flat_control | RCP → RCP | 0.0000 | 3.1401 | 0.0000 | 3.1401 | 0.0000 | —/—/— | 0/0/0 |
| defocus | LCP → LCP | 4.3885 | 7.2458 | 4.4256 | 2.8202 | 0.0371 | 1.00383/1.00381/1.00380 | 0/0/0 |
| defocus | LP → LCP | 4.8866 | 27.5331 | 6.0058 | 21.5273 | 1.1192 | 1.00378/1.00387/1.00376 | 0/0/0 |
| defocus | LP → RCP | 4.3442 | 19.6882 | 4.3101 | 15.3782 | -0.0342 | 1.00411/1.00414/1.00405 | 0/0/0 |
| defocus | RCP → RCP | 4.0515 | 4.9267 | 4.1494 | 0.7772 | 0.0980 | 1.00401/1.00399/1.00402 | 0/0/0 |
| astigmatism | LCP → LCP | 6.0410 | 8.0230 | 6.1050 | 1.9181 | 0.0639 | 1.02029/1.02006/1.02034 | 0/0/0 |
| astigmatism | LP → LCP | 6.3608 | 26.0700 | 6.6194 | 19.4505 | 0.2587 | 1.02149/1.02168/1.02168 | 0/0/0 |
| astigmatism | LP → RCP | 5.2432 | 19.7843 | 5.4664 | 14.3179 | 0.2232 | 1.01965/1.02082/1.02069 | 0/0/0 |
| astigmatism | RCP → RCP | 5.1648 | 5.8146 | 5.3156 | 0.4990 | 0.1508 | 1.01958/1.01979/1.02020 | 0/0/0 |

Flat-control A and C are 0 by construction: each flat image is decoded against itself as the reference.
These rows check numerical consistency only; B is the informative flat-control value.
B−C and C−A compare RMS values. They do not decompose the underlying error field.
Gain uses the injected wavefront as an offline diagnostic.
LCP and RCP have different aperture sampling. Compare within the same channel first.

| ID | Dimensions nm | Sites | Cross Δ pp | Co Δ pp | Max cross phase Δ° | Accepted |
|---:|---|---:|---:|---:|---:|---|
| 0 | 100×225 | 2456723 | -27.051 | +15.288 | 34.662 | True |
| 2 | 75×225 | 894498 | +7.644 | -7.365 | 11.399 | True |
| 3 | 75×250 | 1939239 | +1.504 | -0.726 | 13.051 | True |
| 4 | 100×200 | 2418707 | +11.777 | -12.030 | 19.361 | True |
| 5 | 100×250 | 1979930 | -5.995 | +8.265 | 22.980 | True |
| 6 | 125×200 | 1932675 | -53.017 | +11.053 | 18.734 | True |
| 7 | 125×225 | 1154298 | +5.218 | -4.432 | 27.094 | True |
| 8 | 125×250 | 900318 | -21.272 | +13.209 | 36.291 | True |
| 9 | 75×212.5 | 254848 | +9.227 | -9.286 | 10.389 | True |
| 10 | 125×237.5 | 1428806 | -0.860 | +1.248 | 29.487 | True |
| 11 | 112.5×250 | 1564954 | -8.712 | +8.713 | 24.910 | True |

Library IDs [1] have zero sites in this layout and were not simulated.

The report is a normal-incidence material sensitivity study. Measured film n/k, finite-array coupling, angular Jones response and the detector stack were outside this model.

## Jones magnitude and phase controls

Each control uses the nominal reference. These numerical interventions need not describe a realizable film.
The RMS values contain coherent interactions and cannot be added as independent terms.

| Wavefront | Input → readout | Magnitude only nm | Phase only nm | Full change nm |
|---|---|---:|---:|---:|
| flat_control | LCP → LCP | 3.553 | 2.587 | 6.310 |
| flat_control | LP → LCP | 8.974 | 7.821 | 25.356 |
| flat_control | LP → RCP | 8.458 | 5.648 | 18.148 |
| flat_control | RCP → RCP | 0.645 | 3.664 | 3.140 |
| defocus | LCP → LCP | 5.257 | 5.123 | 7.246 |
| defocus | LP → LCP | 9.403 | 11.185 | 27.533 |
| defocus | LP → RCP | 8.264 | 6.478 | 19.688 |
| defocus | RCP → RCP | 4.072 | 5.298 | 4.927 |
| astigmatism | LCP → LCP | 6.715 | 6.288 | 8.023 |
| astigmatism | LP → LCP | 10.165 | 10.192 | 26.070 |
| astigmatism | LP → RCP | 9.272 | 8.137 | 19.784 |
| astigmatism | RCP → RCP | 5.288 | 6.242 | 5.815 |

## Spatial flat-reference bias

| Wavefront | Input → readout | Correlation of B−C with flat B map | B after flat bias subtraction nm | C RMS nm | A RMS nm |
|---|---|---:|---:|---:|---:|
| defocus | LCP → LCP | 0.99977 | 4.502 | 4.426 | 4.388 |
| astigmatism | LCP → LCP | 0.99959 | 6.107 | 6.105 | 6.041 |
| defocus | LP → LCP | 0.99890 | 5.122 | 6.006 | 4.887 |
| astigmatism | LP → LCP | 0.99991 | 6.615 | 6.619 | 6.361 |
| defocus | LP → RCP | 0.99833 | 4.338 | 4.310 | 4.344 |
| astigmatism | LP → RCP | 0.99979 | 5.450 | 5.466 | 5.243 |
| defocus | RCP → RCP | 0.99083 | 4.107 | 4.149 | 4.051 |
| astigmatism | RCP → RCP | 0.99399 | 5.215 | 5.316 | 5.165 |

Open issue: subtracting the flat B map gives a lower RMS than the full perturbed-reference recalibration by more than 0.5 nm in defocus LP → LCP (5.12 vs C 6.01, A 4.89 nm). The C−A residual in this channel is therefore not explained by the flat-reference bias alone, and its source (for example the reference fit itself) has not been identified.

## Camera collection under flat illumination

| Input | A (% incident) | C (% incident) |
|---|---:|---:|
| LCP | 95.137 | 88.378 |
| LP | 95.154 | 88.281 |
| RCP | 95.122 | 88.361 |

## Representative mesh checks

| ID | Cross Δ coarse/fine pp | Cross phase Δ coarse/fine deg | ‖ΔJ‖ coarse/fine | ‖ΔJ‖ grid change % | Fine time/energy gate |
|---:|---:|---:|---:|---:|---|
| 0 | -27.051 / -28.905 | 34.662 / 34.765 | 1.0220 / 1.0294 | +0.7 | True |
| 4 | 11.777 / 11.771 | 19.361 / 19.511 | 0.5562 / 0.5625 | +1.1 | True |
| 6 | -53.017 / -56.123 | 18.734 / 22.783 | 0.7180 / 0.8015 | +11.6 | True |

The gate column is the time/energy check of each run, not a grid-convergence criterion.
The index-induced Jones change ‖ΔJ‖ moves by up to 11.6% between the 12.5 and 8.33 nm grids, so the per-shape sensitivities above carry a grid uncertainty of about that size. The full-chip B and C values use the 12.5 nm library and were not repeated on the fine grid.

## Tilt-calibration transfer to held-out curved inputs

| Input → readout | Wavefront | C RMS before/after nm |
|---|---|---:|
| LCP → LCP | defocus | 4.426 / 4.366 |
| LCP → LCP | astigmatism | 6.105 / 6.056 |
| LP → LCP | defocus | 6.006 / 5.904 |
| LP → LCP | astigmatism | 6.619 / 6.568 |
| LP → RCP | defocus | 4.310 / 3.728 |
| LP → RCP | astigmatism | 5.466 / 5.316 |
| RCP → RCP | defocus | 4.149 / 3.598 |
| RCP → RCP | astigmatism | 5.316 / 5.169 |

## Shot/read-noise check at equal modeled incident flux

The nominal flat peak sets the common exposure scale within each input mode.
The nominal and perturbed images retain their actual relative brightness.
Each entry is the mean ± sample SD over 3 noise seeds.
Failed fits are non-converged or at-bound fits. High-residual fits passed convergence but exceed the image-fit residual flag; the fraction is over all apertures of the 3 seeds.

| Nominal peak e⁻ | Input → readout | Wavefront | A RMS nm | C RMS nm | A/C failed fits | A/C high-residual fits % |
|---:|---|---|---:|---:|---|---|
| 100 | LCP → LCP | defocus | 9.48 ± 0.91 | 9.34 ± 0.53 | 0/0 | 99 / 100 |
| 100 | LCP → LCP | astigmatism | 11.40 ± 1.67 | 12.04 ± 1.40 | 0/0 | 97 / 100 |
| 100 | LP → LCP | defocus | 9.48 ± 0.86 | 13.54 ± 1.98 | 0/0 | 98 / 100 |
| 100 | LP → LCP | astigmatism | 10.99 ± 1.17 | 12.00 ± 0.76 | 0/0 | 98 / 100 |
| 100 | LP → RCP | defocus | 9.84 ± 0.59 | 13.03 ± 2.53 | 0/0 | 100 / 100 |
| 100 | LP → RCP | astigmatism | 10.94 ± 2.98 | 11.65 ± 1.76 | 0/0 | 99 / 100 |
| 100 | RCP → RCP | defocus | 10.42 ± 2.90 | 11.11 ± 1.66 | 0/0 | 97 / 100 |
| 100 | RCP → RCP | astigmatism | 11.59 ± 2.29 | 10.78 ± 1.74 | 0/0 | 96 / 100 |
| 1000 | LCP → LCP | defocus | 5.93 ± 0.38 | 5.98 ± 0.40 | 0/0 | 0 / 0 |
| 1000 | LCP → LCP | astigmatism | 6.55 ± 0.21 | 6.73 ± 0.32 | 0/0 | 0 / 0 |
| 1000 | LP → LCP | defocus | 5.52 ± 0.84 | 5.73 ± 0.42 | 0/0 | 0 / 0 |
| 1000 | LP → LCP | astigmatism | 7.27 ± 0.73 | 7.28 ± 0.31 | 0/0 | 0 / 0 |
| 1000 | LP → RCP | defocus | 5.26 ± 0.85 | 5.49 ± 0.74 | 0/0 | 0 / 0 |
| 1000 | LP → RCP | astigmatism | 5.98 ± 0.88 | 5.64 ± 0.15 | 0/0 | 0 / 0 |
| 1000 | RCP → RCP | defocus | 5.63 ± 0.53 | 5.34 ± 0.36 | 0/0 | 0 / 0 |
| 1000 | RCP → RCP | astigmatism | 5.64 ± 0.93 | 6.84 ± 1.01 | 0/0 | 0 / 0 |

At 100 e⁻, 96–100% of fits are high-residual in every case. This level is below the regime where the spot-pair fit is reliable, and the A/C differences there mostly lie within about two seed SDs. Treat the 100 e⁻ rows as a low-light failure indicator, not as a calibration comparison.
