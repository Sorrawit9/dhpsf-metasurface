# New-chip system screening

| Kind | Case | Input/readout | Peak electrons | OPD RMS mean (nm) | Failed fits |
|---|---|---|---:|---:|---:|
| clean | astigmatism | LCP/LCP | 0.0 | 6.0410 | 0 |
| clean | astigmatism | LP/LCP | 0.0 | 6.3608 | 0 |
| clean | astigmatism | LP/RCP | 0.0 | 5.2432 | 0 |
| clean | astigmatism | RCP/RCP | 0.0 | 5.1648 | 0 |
| clean | defocus | LCP/LCP | 0.0 | 4.3885 | 0 |
| clean | defocus | LP/LCP | 0.0 | 4.8866 | 0 |
| clean | defocus | LP/RCP | 0.0 | 4.3442 | 0 |
| clean | defocus | RCP/RCP | 0.0 | 4.0515 | 0 |
| clean | flat_control | LCP/LCP | 0.0 | 0.0000 | 0 |
| clean | flat_control | LP/LCP | 0.0 | 0.0000 | 0 |
| clean | flat_control | LP/RCP | 0.0 | 0.0000 | 0 |
| clean | flat_control | RCP/RCP | 0.0 | 0.0000 | 0 |
| clean | sinusoidal | LCP/LCP | 0.0 | 1.7405 | 0 |
| clean | sinusoidal | LP/LCP | 0.0 | 1.8679 | 0 |
| clean | sinusoidal | LP/RCP | 0.0 | 1.4276 | 0 |
| clean | sinusoidal | RCP/RCP | 0.0 | 1.3632 | 0 |
| clean | tilt_xy | LCP/LCP | 0.0 | 21.7040 | 0 |
| clean | tilt_xy | LP/LCP | 0.0 | 21.4550 | 0 |
| clean | tilt_xy | LP/RCP | 0.0 | 20.8136 | 0 |
| clean | tilt_xy | RCP/RCP | 0.0 | 20.8162 | 0 |
| poisson_read | defocus | LCP/LCP | 100 | 10.1147 | 0 |
| poisson_read | defocus | LCP/LCP | 1000 | 5.9190 | 0 |
| poisson_read | defocus | LCP/LCP | 10000 | 4.5668 | 0 |
| poisson_read | defocus | LP/LCP | 100 | 8.4501 | 0 |
| poisson_read | defocus | LP/LCP | 1000 | 5.4805 | 0 |
| poisson_read | defocus | LP/LCP | 10000 | 4.8382 | 0 |
| poisson_read | defocus | LP/RCP | 100 | 9.6410 | 0 |
| poisson_read | defocus | LP/RCP | 1000 | 5.3265 | 0 |
| poisson_read | defocus | LP/RCP | 10000 | 4.3606 | 0 |
| poisson_read | defocus | RCP/RCP | 100 | 11.6402 | 0 |
| poisson_read | defocus | RCP/RCP | 1000 | 5.5608 | 0 |
| poisson_read | defocus | RCP/RCP | 10000 | 4.1694 | 0 |
| rotation_tolerance | rotation_sigma1 | LCP/LCP | 0.0 | 0.0686 | 0 |
| rotation_tolerance | rotation_sigma1 | LP/LCP | 0.0 | 0.0796 | 0 |
| rotation_tolerance | rotation_sigma1 | LP/RCP | 0.0 | 0.0659 | 0 |
| rotation_tolerance | rotation_sigma1 | RCP/RCP | 0.0 | 0.0636 | 0 |
| rotation_tolerance | rotation_sigma2 | LCP/LCP | 0.0 | 0.1294 | 0 |
| rotation_tolerance | rotation_sigma2 | LP/LCP | 0.0 | 0.1728 | 0 |
| rotation_tolerance | rotation_sigma2 | LP/RCP | 0.0 | 0.1730 | 0 |
| rotation_tolerance | rotation_sigma2 | RCP/RCP | 0.0 | 0.1723 | 0 |
| rotation_tolerance | rotation_sigma5 | LCP/LCP | 0.0 | 0.3068 | 0 |
| rotation_tolerance | rotation_sigma5 | LP/LCP | 0.0 | 0.4556 | 0 |
| rotation_tolerance | rotation_sigma5 | LP/RCP | 0.0 | 0.4641 | 0 |
| rotation_tolerance | rotation_sigma5 | RCP/RCP | 0.0 | 0.3805 | 0 |

- Known layout and channel identity; bounded +/-8 um template shifts, not blind assignment.
- Noiseless same-model reference; photon budgets are per-input reference peaks, not equal incident photons.
- Poisson shot noise and 3-electron read noise assumed, no measured detector calibration.
- Three seeds per photon level; no statistical yield claim.
- Rotation errors use one independent random field per level; no dimensional/material/fabrication yield validation.
- Normal-incidence library and analytic rotations; neighbor coupling and real oblique response remain separate FDTD tasks.