# Local repair round 3

Used CPU affinity 0-3 (four cores). Compared three edge pairs using both circular inputs; original R baselines reused from the completed audit.

| Site | Selected | Before error | After error | Reduction |
|---|---|---:|---:|---:|
| edge_left | replace_62 | 0.240839 | 0.079911 | 66.82% |
| edge_top | replace_62 | 0.242764 | 0.072334 | 70.20% |
| edge_right | replace_62 | 0.301579 | 0.178805 | 40.71% |

New changed pillars: 3; total changes from original: 6. Earlier three changes preserved exactly.

Error is squared complex-field distance to the desired mean field, including amplitude and phase. Acceptance requires energy closure, settling and no worse target error for either input. Smaller error does not guarantee greater transmitted power.

The full-aperture Jones/Fresnel forward model was rerun on the exported layout: 30 cross-polarized and 30 unfiltered-intensity probes. All 16 curvature probes retain two tracked lobes; tilt tracking error is below 0.2 micrometres. This model still uses isolated-post coefficients; it does not import local neighbor correction into a full-lens Maxwell model.

Limits: periodic two-pillar neighborhoods, 12.5 nm raster, assumed lossless material indices, sparse selected locations, normal-incidence pillar responses. No experimental validation, detector pixels/noise or decoder. Whole-lens efficiency remains unvalidated.

Output: ../repaired_layout_round3/pillar_layout.csv. Verification: verification.json.
