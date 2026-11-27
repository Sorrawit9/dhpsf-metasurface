# Nine-entry full Jones trial library

Trial-usable entries: 6 / 9.
Two true linear input polarizations; no diagonal-only assumption.
Independent circular-input field prediction error: 5.314762e-05.

| W x L nm | Mean converted % | Phase x deg | Phase y deg | Axis energy error % | Time check | Trial usable |
|---|---:|---:|---:|---:|---|---|
| 75 x 200 | 66.911 | 69.141 | -179.189 | 0.001 | True | True |
| 75 x 225 | 86.324 | 76.007 | -143.203 | 0.024 | True | True |
| 75 x 250 | 97.168 | 82.656 | -109.758 | 0.607 | False | False |
| 100 x 200 | 83.235 | 119.642 | -107.039 | 0.666 | False | False |
| 100 x 225 | 99.267 | 131.679 | -56.173 | 0.247 | True | True |
| 100 x 250 | 89.170 | 143.175 | -31.517 | 0.089 | True | True |
| 125 x 200 | 79.794 | -166.197 | -37.763 | 0.222 | False | False |
| 125 x 225 | 86.754 | -147.549 | 6.649 | 0.038 | True | True |
| 125 x 250 | 91.792 | -130.254 | 56.743 | 0.027 | True | True |

{
  "min_cross_power_mean": 0.7,
  "count": 5,
  "largest_gap_mod_pi_deg": 71.3023398444254
}

Nine sparse shapes do not establish complete joint-phase coverage.
Only 100x225 has second-grid full-Jones validation; other shapes are single-grid trials.
Component-aligned material assignment passed representative symmetry tests; all four measured entries are retained.
Constant lossless n=2.2 is assumed, not measured.
Residual-field decay is separate from target-frequency convergence.
No neighbor, whole-chip or fabrication validation; old n=2 library and chip were not replaced.