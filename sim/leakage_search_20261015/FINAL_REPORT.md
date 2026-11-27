# Completed leakage-reduction simulation iteration

**Result: improved reconstructed optical model. This is not fabrication qualification or experimental-chip validation.**

Four CPU cores throughout. Screened eight circular-input unit-cell cases (including one baseline control), repeated five at 800 fs, and checked three at 6.25 nm with geometry preserved. Two new shapes passed the finite acceptance gates; the best screened lookup uses one new shape, 75 x 262.5 nm. Height remains 1000 nm and pitch 350 nm.

The mapping objective now adds a co-polarized-power penalty of weight 2 to the original joint complex-field error. The finite screen tested weights 0, 0.5, 1 and 2, retained phase RMS <=12 degrees, and ranked desired pupil-mode overlap. This is a design heuristic, not a proof of global optimality. The final energy comparison uses actual propagated images, not that proxy.

| Channel | Useful light before | Useful light after | Gain (percentage points) | Leakage before | Leakage after |
|---|---:|---:|---:|---:|---:|
| LCP | 56.80% | 58.68% | +1.89 | 23.03% | 19.67% |
| RCP | 48.90% | 50.49% | +1.59 | 23.03% | 19.67% |

Same definition in both models: union of two ideal-reference disks of radius 4 um per complete aperture, 1.67 um camera pixels with fractional-area ROI weights, divided by scalar incident norm over the entire 1.44 mm chip. RCP useful light excludes 72 partial edge windows. Other converted light increases slightly: the reduction in leakage is not entirely converted into useful spot energy.

## PSF shape checks

| Channel | Complete apertures | 95th-percentile absolute differential rotation | 95th-percentile template RMSE / peak |
|---|---:|---:|---:|
| LCP | 324 | 0.351 deg | 0.0024 |
| RCP | 289 | 0.068 deg | 0.0028 |

All 613 template fits converged. The 2% peak-normalized RMS and 1-degree differential-rotation gates are operational shape screens, not detector-noise or decoder-accuracy validation. Synthetic 0, 1 and 9.4-degree phase ramps were propagated in LCP, RCP and LP; normal-incidence Jones responses were held fixed, so this does not validate the paper angular dynamic range.

## Candidate decisions

| Shape (nm) | Temporal gate | Fine-grid gate | Selected |
|---|---|---|---|
| 75 x 262.5 | True | True | True |
| 87.5 x 250 | True | True | False |
| 100 x 262.5 | True | False | False |
| 112.5 x 262.5 | False | False | False |
| 125 x 262.5 | False | False | False |
| 150 x 262.5 | False | False | False |
| 162.5 x 250 | False | False | False |

87.5 x 250 nm passed the unit-cell screens but was not selected by the joint pupil-mode/leakage tradeoff. 100 x 262.5 nm retains a final field of 0.0524 on the fine grid and fails the declared 0.02 settling screen; it is excluded, not declared physically unusable.

## What remains unverified

- SiNx index 2.0 and silica index 1.46 are assumed and lossless; no measured film dispersion was supplied.
- Temporal stability uses coarse-grid 400/800 fs comparisons. Fine-grid entries have one 400 fs run plus an energy/low-tail screen; this is not asymptotic temporal convergence.
- Mesh checks apply to new unit cells. The inherited baseline library uses its existing mixed-grid validation; whole-chip optical grid/FFT refinement and new Maxwell neighborhood checks were not run in this iteration.
- Whole-chip optics use a local Jones effective pupil and scalar angular spectrum. All-post coupling, the glass/adhesive package, detector noise and a wavefront decoder remain unvalidated.

## Files and reproducibility

- `design/effective_chip_pupil.npz`: full reconstructed geometry draft via axis, library IDs and rotations; `design/library.json` supplies dimensions and complex coefficients.
- `design/library_used_during_simulation.json`: original validation metadata used by the optical run. The final metadata were refreshed only after an exact coefficient-and-mapping signature match; no physical parameters changed.
- `FINAL_VERIFICATION.json`, `validated_library.json`, `source_calibration.json`, `fine400/`, `long800/`, `screen400/`: evidence and raw fields.
- `design_edge_energy/`: all-aperture and energy results. Baseline files remain untouched; `accepted_one_shape/` preserves the intermediate zero-penalty design.

No simulation remains running for this iteration. No fabrication-ready GDS or measured-efficiency claim.
