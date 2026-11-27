# Whole reconstructed chip: n=2.2, mesh-library 12.5 nm

Sites: 16,924,996; width 1439.900 um; 12 shapes; wavelength 532 nm; distance 470 um.

| Synthetic tilt (deg) | Input | Output norm (%) | Camera collected / incident (%) |
|---|---|---:|---:|
| 0.0 | LCP | 95.5669 | 95.1367 |
| 0.0 | RCP | 95.5669 | 95.1219 |
| 0.0 | LP | 95.5926 | 95.1544 |
| 1.0 | LCP | 95.5669 | 95.1362 |
| 1.0 | RCP | 95.5668 | 95.1213 |
| 1.0 | LP | 95.5926 | 95.1539 |
| 9.4 | LCP | 95.5662 | 95.0994 |
| 9.4 | RCP | 95.5661 | 95.0785 |
| 9.4 | LP | 95.5912 | 95.1141 |

## Limits
- Reconstructed phase windows and boundaries, not original GDS.
- 12.5 nm normal-incidence library; analytic rotation at every site.
- Only one geometry rotation-screened at three angles; rotation mesh audit incomplete.
- Local periodic approximation, no full-chip neighbor coupling.
- Tilt imposed as a phase ramp; no angle-dependent Jones data or dynamic-range validation.
- Scalar ASM, effective pitch cells; no detector noise, optical stack or decoder.
- Camera collection is not focusing efficiency.

Verification: sampled mapping vs brute force; direct matrix rotations; propagation energy; camera integrals; original files preserved.