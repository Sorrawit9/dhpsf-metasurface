# Prototype pipeline through stage 3

1. Spatial audit: ten nearest-neighbor pairs from the existing lens were simulated in FDTDX with a 12.5 nm mesh. Outer-aperture, middle and central samples include smooth and high-contrast neighborhoods.

Numerical screening resolved 10/10 sites. Among resolved samples, median absolute cross-phase discrepancy is 20.24° and maximum is 29.21°. Median absolute normal-order cross-power discrepancy is 5.64 percentage points; maximum is 37.76 percentage points. These are deliberately selected samples, not an aperture-wide average.

2. Local correction: independent-cell smoothing candidates were generated but did not change the strongest phase-error site. Direct replacements were tested at one strong phase-error site and one strong cross-power-loss site. Selection requires energy-valid results for both circular inputs, lower mean squared error to the actual complex-field targets, and no worsening of either input beyond numerical tolerance.

| Site | Selected trial | Original joint target error | Selected joint target error | Adopted? |
|---|---|---:|---:|---|
| middle_change | replace_62 | 0.16366 | 0.08850 | True |
| middle_lower | uniform_125 | 0.19429 | 0.02888 | True |

The exported draft contains 41,073 pillars and 2 local geometry changes. It preserves the prior full layout separately. Tests support these periodic-pair changes, not full 2D neighborhoods or all similar geometry transitions.

3. Forward wavefront tests: the original and modified layouts were propagated using their local Jones coefficients plus scalar Fresnel diffraction at z=470 µm. Both target channels were tested with x tilts ±0.5°/±1°, y tilts ±1°, and optical-path curvature radii ±4/±8/±16/±32 mm.

| Layout | Largest tilt-tracking residual | Curvature probes with two dominant peaks |
|---|---:|---:|
| Original | 0.1391 µm | 16/16 |
| Modified draft | 0.1391 µm | 16/16 |

| Channel, modified draft | Shift for +1° x tilt | Rotation for R=−8 mm | Rotation for R=+8 mm |
|---|---:|---:|---:|
| LCP | 8.200 µm | +14.63° | -14.67° |
| RCP | 8.200 µm | +5.12° | -5.12° |

Interpretation: input tilt moves the pattern midpoint; input curvature rotates its two-lobe axis. These are forward-model calibration signals. The residual is a numerical peak-tracking error relative to f·sin(tilt), not a demonstrated sensor resolution.

Unfiltered continuous-plane intensities include co-polarization leakage. The modified layout retains two dominant peaks in 16/16 curvature probes; its largest tilt-tracking residual is 0.1391 µm. This is not a camera-pixel or noise test.

Validation: incident reference/Fresnel check, modal field-power/Poynting consistency, integration-window repeats where needed, both-input local target comparison, unchanged aperture/count/bounds, FFT Parseval, and predicted tilt shift.

Remaining limits: assumed lossless material indices; rotated-cell staircasing; finite mesh and integration accuracy; sparse periodic pair tests; the 110×260 nm / 10 nm library entry excluded from the spatial audit; normal-incidence pillar coefficients used in tilted-wavefront probes. Other geometry transitions remain uncorrected. No full-lens Maxwell solve, camera-pixel integration, noise test or decoder has been performed. The earlier ≈60% Jones/Fresnel focusing efficiency is not validated or corrected by this work.

Files: neighbor_audit/REPORT.md; local_repairs/fdtd/results.json; repaired_layout/pillar_layout.csv; wavefront_test/repaired/wavefront_psfs.png; wavefront_test/repaired/calibration_curves.png.
