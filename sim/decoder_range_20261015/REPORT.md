# Discrete wide-angle decoder test

PASS_ALL_DECLARED_PROBES

Uniform plane-wave tilt, common wavefront in both spin channels, noiseless coherent LP exposure.

No input angles passed to decoder. Whole-frame LP registration with finite borders, then local template shifts at calibrated layout centres.

Predeclared success: >=99% of complete apertures in EACH channel have converged, unbounded local fits and <=0.2 deg 3D direction error; competing global correlation peak / main peak <=0.95.

| Input tilt | Azimuth | LCP recovered | RCP recovered | LCP success | RCP success | Competing peak | Pass |
|---:|---:|---:|---:|---:|---:|---:|---|
| -9.4 | 0 | -9.4259 | -9.4293 | 100.00% | 100.00% | 0.9049 | True |
| -8 | 0 | -8.0240 | -8.0265 | 100.00% | 100.00% | 0.3596 | True |
| -6 | 0 | -6.0190 | -6.0207 | 100.00% | 100.00% | 0.3531 | True |
| -4 | 0 | -4.0126 | -4.0137 | 100.00% | 100.00% | 0.3474 | True |
| -2 | 0 | -2.0062 | -2.0066 | 100.00% | 100.00% | 0.3435 | True |
| 0 | 0 | 0.0000 | 0.0000 | 100.00% | 100.00% | 0.3421 | True |
| 2 | 0 | 2.0063 | 2.0066 | 100.00% | 100.00% | 0.3434 | True |
| 4 | 0 | 4.0132 | 4.0137 | 100.00% | 100.00% | 0.3473 | True |
| 6 | 0 | 6.0204 | 6.0206 | 100.00% | 100.00% | 0.3530 | True |
| 8 | 0 | 8.0270 | 8.0264 | 100.00% | 100.00% | 0.3597 | True |
| 9.4 | 0 | 9.4303 | 9.4290 | 100.00% | 100.00% | 0.9043 | True |
| -9.4 | 45 | -9.4235 | -9.4310 | 100.00% | 100.00% | 0.3630 | True |
| 9.4 | 45 | 9.4346 | 9.4310 | 100.00% | 100.00% | 0.3600 | True |
| -9.4 | 90 | -9.4229 | -9.4279 | 100.00% | 100.00% | 0.9062 | True |
| 9.4 | 90 | 9.4329 | 9.4316 | 100.00% | 100.00% | 0.9042 | True |
| -9.4 | 135 | -9.4268 | -9.4299 | 100.00% | 100.00% | 0.3618 | True |
| 9.4 | 135 | 9.4315 | 9.4317 | 100.00% | 100.00% | 0.3566 | True |

## Limits
- Normal-incidence Jones responses fixed; this does not validate physical angle-dependent post transmission or whole-chip Maxwell.
- Known finite-array calibration and common global tilt are used; this does not validate blind PSF classification or independent slopes per aperture.
- Finite borders help disambiguate periodic shifts; results need not apply to a cropped interior-only image.
- Only declared discrete angles/azimuths tested. No assertion of all intermediate angles, arbitrary wavefronts, noise robustness or experimental +/-9.4 deg operation.
- No glass/adhesive stack, measured material dispersion or fabrication errors.
