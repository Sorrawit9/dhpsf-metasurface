# Chip orientation diagnosis and localization correction

The physical geometry and original camera data are unchanged. Four CPUs were enforced. Repropagation reproduced the original area-integrated camera outputs within the stated numeric tolerance.

## Root cause and corrected measurement

The original 2.7 um disk centroid is sensitive to peak-pixel selection and truncation of broad non-Gaussian spots. An independent analytic Gaussian-pair test with a true small tilt fails by over 2 degrees. A shared elliptical Gaussian fit with explicit finite-pixel area integration passes the same 12 cases within 0.25 degrees. This improves the localization method; it does not establish that the optical PSF is Gaussian or that the chip matches experiment.

| Channel | Source | Fitted angle relative to 90 deg | Separation (um) | Normalized RMSE |
|---|---|---:|---:|---:|
| LCP | camera | +0.961 deg | 7.990 | 0.0196 |
| LCP | fine_total | +0.999 deg | 7.996 | 0.0235 |
| LCP | fine_cross | +0.913 deg | 7.993 | 0.0236 |
| LCP | fine_ideal | +0.866 deg | 7.997 | 0.0228 |
| RCP | camera | +0.354 deg | 15.488 | 0.0140 |
| RCP | fine_total | +0.378 deg | 15.478 | 0.0173 |
| RCP | fine_cross | +0.386 deg | 15.480 | 0.0173 |
| RCP | fine_ideal | +0.443 deg | 15.484 | 0.0166 |

## All complete apertures

| Channel | Count | Median absolute angle error | 95th percentile | Median spacing |
|---|---:|---:|---:|---:|
| LCP | 324 | 0.742 deg | 1.160 deg | 8.084 um |
| RCP | 289 | 0.336 deg | 0.421 deg | 15.830 um |

## Remaining work

Do not rotate pillars by the old 9-degree estimate. Use a calibrated PSF template or a decoder validated against non-Gaussian reference images before using localization angles as an optimization objective. Retain finite-pixel integration. Further geometry optimization requires quantifying mapped-pupil phase/amplitude errors and their sensitivity, as well as the unmodeled package stack.

- No all-post Maxwell solve, new material data, package model, or measured PSF validation.
- Fine field spacing 0.35 um is the existing effective-pupil pitch, not a new mesh-convergence result.
- Coarse-vs-fine fitted angles and ideal-vs-library differences remain explicit; no blanket claim of zero physical error.
- All complete apertures measured; 72 partial RCP edge windows excluded.
