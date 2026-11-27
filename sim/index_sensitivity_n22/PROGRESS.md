# DH-PSF material-index run

Status: complete. All runs below have finished; results are in [REPORT.md](REPORT.md) and [SUMMARY_TH.md](SUMMARY_TH.md).

The project directory is a standalone research workspace. New scripts and results use independent paths, with the existing n22 layout and baseline camera files as inputs.

- Baseline decode passed 12/12. A fresh optical propagation reproduced all 12 RMS values exactly.
- The 12.5 nm n=2.20 control for 100×225 nm reproduced the saved conversion and phase exactly.
- All eleven used n=2.25 library entries passed the coarse-grid time/energy gates. Library ID 1 has zero sites in the layout and was not simulated.
- The analytic pair test isolated camera interpolation error over 120 pixel-integrated cases.
- The archived raw 6.4 ps x/y phasors for nominal 100×200 reproduce the chip library exactly. A duplicate fresh run was stopped after its x checkpoint and its y 3.2 ps saved checkpoint; the matching archived nominal entry covers that baseline.
- A three-geometry numerical control (IDs 0, 2, 9, about 21.25% of sites) used the new n=2.25 Jones matrices only at those IDs. LP→LCP defocus was A/B/C 4.887/19.343/5.032 nm and astigmatism 6.361/17.656/6.216 nm. This is a mixed-index diagnostic only; the full-library run supersedes it.
- The coarse 100×200 n=2.25 run required the 12.8/14.4 ps checkpoint pair. At 14.4 ps its energy error was 0.00134%. Raw phasors were re-extracted for the final pairs and independently matched the accepted entries.
- Replacing the pre-convergence 6.4 ps matrix with the final matrix changed full-chip RMS by at most 0.026 nm for B, 0.003 nm for C and 0 for A.
- The final full-chip run verified all 36 no-noise cases from the saved arrays, tested 96 noise cases (3 seeds each), and checked tilt calibration against both held-out curved cases. The magnitude/phase control was completed.
- Fine-grid (8.33 nm) checks for 100×225, 100×200 and 125×200 all passed time/energy gates; n=2.25 100×200 passed at 12.8 ps using the 6.4/12.8 ps pair. The gates do not establish grid convergence: ‖ΔJ‖ changes by up to 11.6% (125×200). The full-chip comparison uses the 12.5 nm library.

## Open items

- At 100 e⁻ peak, 96–100% of spot-pair fits are high-residual; those rows indicate low-light failure, not calibration quality.
- LP→LCP defocus: flat-map subtraction (5.12 nm) beats perturbed-reference recalibration (6.01 nm). The C−A +1.12 nm residual is unexplained.
- Full-chip B/C not repeated on the 8.33 nm library; per-shape grid uncertainty ~10%.
