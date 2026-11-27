# Spatial nearest-neighbor audit

Ten selected pairs from a radius-40 µm simulated lens layout. Each pair is periodically repeated in a 700×350 nm FDTDX domain; vertical pairs are rotated together into the same domain. 12.5 nm grid, 532 nm light, one circular input, assumed lossless SiNx n=2 and silica n=1.46. Both scalar focusing predictions and original per-pillar geometry files are unchanged.

The compared signal is the normal transmitted diffraction order. It is not main-lobe focusing efficiency. Selected cases include near-central, middle and outer-aperture locations, using nearest eligible neighbors or high-contrast neighbors within 3 µm of specified target locations. These deliberate samples are not a random or aperture-weighted survey.

| # | Site | Position µm | Shapes nm | Duration fs | Phase difference | Cross power difference | Energy error | Status |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | center_smooth | 4.02, 3.85 | 62.5×262.5, 62.5×262.5 | 400 | -2.58° | -2.91 pp | -0.001% | numerical screening passed |
| 2 | center_change | 0.00, 0.17 | 137.5×250, 100×250 | 1600 | -25.51° | +9.10 pp | -0.035% | numerical screening passed |
| 3 | middle_smooth | -10.15, 9.97 | 75×250, 75×250 | 400 | -1.93° | -5.49 pp | +0.001% | numerical screening passed |
| 4 | middle_change | -14.70, -0.17 | 137.5×250, 75×250 | 800 | -28.98° | +12.47 pp | -0.141% | numerical screening passed |
| 5 | middle_y | 0.17, 22.05 | 112.5×225, 100×250 | 800 | +0.39° | -0.43 pp | -0.047% | numerical screening passed |
| 6 | middle_lower | 22.05, -13.12 | 125×250, 137.5×250 | 1600 | -14.98° | -37.76 pp | -0.021% | numerical screening passed |
| 7 | edge_right | 33.95, 5.07 | 62.5×262.5, 137.5×250 | 800 | -26.17° | +1.52 pp | -0.052% | numerical screening passed |
| 8 | edge_left | -35.88, 4.90 | 137.5×250, 75×250 | 800 | -28.65° | -6.46 pp | -0.031% | numerical screening passed |
| 9 | edge_top | 2.80, 36.23 | 75×250, 137.5×250 | 400 | -29.21° | -4.48 pp | -0.073% | numerical screening passed |
| 10 | edge_bottom | -9.97, -35.00 | 125×250, 125×250 | 1600 | +3.80° | -5.80 pp | -0.142% | numerical screening passed |

Numerical checks: homogeneous-pulse incident reference and bare-interface Fresnel transmission; |T+R−1|<0.5%; low last-field magnitude (<0.02) or two energy-valid windows with phase drift <1° and cross-power drift <0.5 percentage points. Normal-order electric-field power agrees with Poynting flux within 0.5 percentage points. Rasters of unrotated odd/even-cell geometries were checked against the original library code. Screening is not proof of asymptotic phase convergence.

Longer integrations are recorded in histories.json. Where a repeat exists, its change is reported below; initial-only cases have no duration-convergence test.

- center_change: 800→1600 fs changed phase by -0.014° and cross power by +0.203 pp.
- middle_change: 400→800 fs changed phase by +0.096° and cross power by +0.386 pp.
- middle_y: 400→800 fs changed phase by -0.008° and cross power by -0.017 pp.
- middle_lower: 800→1600 fs changed phase by +0.123° and cross power by +0.091 pp.
- edge_right: 400→800 fs changed phase by +0.041° and cross power by +0.107 pp.
- edge_left: 400→800 fs changed phase by -0.060° and cross power by +0.021 pp.
- edge_bottom: 800→1600 fs changed phase by +0.106° and cross power by -0.256 pp.

Limits:
- The 110×260 nm library entry uses a 10 nm grid and is excluded from this mesh-matched audit.
- Sparse, deliberately selected samples are not an aperture-weighted estimate.
- Periodic pairs omit the full 2D neighborhood. Vertical pairs are rotated 90 degrees as a whole.
- Discrepancies combine coupling, rotation staircasing, finite duration and periodic-pair diffraction.
- Whole-lens ≈60% efficiency remains a Jones/Fresnel prediction.

The earlier ≈60% whole-aperture main-lobe prediction is neither validated nor corrected by this sparse audit. If a location has substantial discrepancy, test a larger neighborhood and a finer rotated-geometry mesh before optimizing its geometry.
