# DH-PSF n22 material-index sensitivity

n=2.20 nominal and n=2.25 perturbed at 532 nm on the same physical layout.
Local unit-cell Jones matrices propagated by scalar ASM at 470 µm with 1.67 µm camera pixels.
A uses nominal images and reference. B uses perturbed images and nominal reference.
C uses the exact B images and a perturbed reference.

Jones time/energy gates rejected nominal IDs [] and perturbed IDs [4].
System results are provisional because at least one used matrix failed the gates.

| Wavefront | Input → readout | A RMS nm | B RMS nm | C RMS nm | B−C nm | C−A nm | Gain A/B/C | Failed fits A/B/C |
|---|---|---:|---:|---:|---:|---:|---|---|
| flat_control | LCP → LCP | 0.0000 | 6.2984 | 0.0000 | 6.2984 | 0.0000 | —/—/— | 0/0/0 |
| flat_control | LP → LCP | 0.0000 | 25.3801 | 0.0000 | 25.3801 | 0.0000 | —/—/— | 0/0/0 |
| flat_control | LP → RCP | 0.0000 | 18.1741 | 0.0000 | 18.1741 | 0.0000 | —/—/— | 0/0/0 |
| flat_control | RCP → RCP | 0.0000 | 3.1338 | 0.0000 | 3.1338 | 0.0000 | —/—/— | 0/0/0 |
| defocus | LCP → LCP | 4.3885 | 7.2363 | 4.4254 | 2.8109 | 0.0369 | 1.00383/1.00381/1.00380 | 0/0/0 |
| defocus | LP → LCP | 4.8866 | 27.5550 | 6.0088 | 21.5462 | 1.1222 | 1.00378/1.00387/1.00376 | 0/0/0 |
| defocus | LP → RCP | 4.3442 | 19.7124 | 4.3099 | 15.4026 | -0.0344 | 1.00411/1.00414/1.00405 | 0/0/0 |
| defocus | RCP → RCP | 4.0515 | 4.9220 | 4.1495 | 0.7726 | 0.0980 | 1.00401/1.00399/1.00402 | 0/0/0 |
| astigmatism | LCP → LCP | 6.0410 | 8.0159 | 6.1049 | 1.9111 | 0.0638 | 1.02029/1.02006/1.02034 | 0/0/0 |
| astigmatism | LP → LCP | 6.3608 | 26.0926 | 6.6200 | 19.4726 | 0.2592 | 1.02149/1.02169/1.02168 | 0/0/0 |
| astigmatism | LP → RCP | 5.2432 | 19.8086 | 5.4661 | 14.3425 | 0.2229 | 1.01965/1.02082/1.02069 | 0/0/0 |
| astigmatism | RCP → RCP | 5.1648 | 5.8123 | 5.3152 | 0.4971 | 0.1504 | 1.01958/1.01979/1.02020 | 0/0/0 |

B−C and C−A compare RMS values. They do not decompose the underlying error field.
Gain uses the injected wavefront as an offline diagnostic.
LCP and RCP have different aperture sampling. Compare within the same channel first.

| ID | Dimensions nm | Sites | Cross Δ pp | Co Δ pp | Max cross phase Δ° | Accepted |
|---:|---|---:|---:|---:|---:|---|
| 0 | 100×225 | 2456723 | -27.051 | +15.288 | 34.662 | True |
| 2 | 75×225 | 894498 | +7.644 | -7.365 | 11.399 | True |
| 3 | 75×250 | 1939239 | +1.504 | -0.726 | 13.051 | True |
| 4 | 100×200 | 2418707 | +11.550 | -12.037 | 19.375 | False |
| 5 | 100×250 | 1979930 | -5.995 | +8.265 | 22.980 | True |
| 6 | 125×200 | 1932675 | -53.017 | +11.053 | 18.734 | True |
| 7 | 125×225 | 1154298 | +5.218 | -4.432 | 27.094 | True |
| 8 | 125×250 | 900318 | -21.272 | +13.209 | 36.291 | True |
| 9 | 75×212.5 | 254848 | +9.227 | -9.286 | 10.389 | True |
| 10 | 125×237.5 | 1428806 | -0.860 | +1.248 | 29.487 | True |
| 11 | 112.5×250 | 1564954 | -8.712 | +8.713 | 24.910 | True |

The report is a normal-incidence material sensitivity study. Measured film n/k, finite-array coupling, angular Jones response and the detector stack were outside this model.

## Camera collection under flat illumination

| Input | A (% incident) | C (% incident) |
|---|---:|---:|
| LCP | 95.137 | 88.345 |
| LP | 95.154 | 88.248 |
| RCP | 95.122 | 88.328 |

## Representative mesh checks

| ID | Cross Δ coarse/fine pp | Cross phase Δ coarse/fine deg | Fine gate |
|---:|---:|---:|---|
No completed matched coarse/fine index-pair available.

## Tilt-calibration transfer to held-out curved inputs

| Input → readout | Wavefront | C RMS before/after nm |
|---|---|---:|
| LCP → LCP | defocus | 4.425 / 4.366 |
| LCP → LCP | astigmatism | 6.105 / 6.056 |
| LP → LCP | defocus | 6.009 / 5.907 |
| LP → LCP | astigmatism | 6.620 / 6.568 |
| LP → RCP | defocus | 4.310 / 3.728 |
| LP → RCP | astigmatism | 5.466 / 5.315 |
| RCP → RCP | defocus | 4.149 / 3.598 |
| RCP → RCP | astigmatism | 5.315 / 5.169 |

## Shot/read-noise check at equal modeled incident flux

The nominal flat peak sets the common exposure scale within each input mode.
The nominal and perturbed images retain their actual relative brightness.

| Nominal peak e⁻ | Input → readout | Wavefront | A/C mean RMS nm | A/C failed fits |
|---:|---|---|---:|---|
| 100 | LCP → LCP | defocus | 9.481 / 9.918 | 0/0 |
| 100 | LCP → LCP | astigmatism | 11.400 / 10.868 | 0/0 |
| 100 | LP → LCP | defocus | 9.480 / 13.815 | 0/0 |
| 100 | LP → LCP | astigmatism | 10.993 / 11.556 | 0/0 |
| 100 | LP → RCP | defocus | 9.836 / 10.883 | 0/0 |
| 100 | LP → RCP | astigmatism | 10.940 / 11.491 | 0/0 |
| 100 | RCP → RCP | defocus | 10.424 / 10.474 | 0/0 |
| 100 | RCP → RCP | astigmatism | 11.592 / 11.064 | 0/0 |
| 1000 | LCP → LCP | defocus | 5.926 / 5.153 | 0/0 |
| 1000 | LCP → LCP | astigmatism | 6.548 / 7.388 | 0/0 |
| 1000 | LP → LCP | defocus | 5.524 / 6.011 | 0/0 |
| 1000 | LP → LCP | astigmatism | 7.266 / 8.109 | 0/0 |
| 1000 | LP → RCP | defocus | 5.265 / 5.004 | 0/0 |
| 1000 | LP → RCP | astigmatism | 5.982 / 6.644 | 0/0 |
| 1000 | RCP → RCP | defocus | 5.633 / 4.634 | 0/0 |
| 1000 | RCP → RCP | astigmatism | 5.644 / 5.962 | 0/0 |
