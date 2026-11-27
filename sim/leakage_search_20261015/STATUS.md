# Leakage-reduction continuation

Authorized: continue the existing metasurface simulation workflow, using four CPU cores. Preserve the original library and full-chip v2 outputs.

Current screen: `cpu4_runner.py run_unitcell.py --grid 12.5 --duration 400 --polarization circular --shapes 100x250 75x262.5 87.5x250 100x262.5 112.5x262.5 125x262.5 150x262.5 162.5x250 --output .../screen400`.

Interpretation: 100x250 is a baseline check. Other entries are candidates, not accepted replacements. The refractive indices remain explicitly assumed: n(SiNx)=2.0 and n(silica)=1.46, lossless, at 532 nm. No measured film dispersion has been identified in the paper materials examined.

Completion target for this iteration: a reproducible model design with lower co-polarized leakage and higher fixed-ROI useful energy in BOTH circular channels than full-chip v2, with no large PSF deformation. Verify additions using energy closure (<0.5% error), longer duration (cross/co changes <0.5 percentage point; converted phase drift <2 degrees), and a geometry-preserving finer-grid check where additions are selected. Re-run whole-chip optics and the existing fixed 4 um ROI metrics. Record inconclusive checks and keep the baseline if a candidate does not improve both channels. No fabrication or measured-performance claim.

Next: extract complex c=(tx-ty)/2 and a=(tx+ty)/2 from the raw circular-output component ratios referenced to the matching bare interface; compare to circular flux decomposition. Screen library coverage and actual phase-target usage before choosing long-run candidates. Save raw fields and per-stage provenance. Do not alter original outputs in place.

## Live continuation checkpoint

- screen400: eight shapes completed on four CPU cores. long800: five shapes completed. Do not rerun these folders.
- Source calibration passed against original 100x250 paired-linear entry: cross power difference -0.135 percentage point; converted phase -0.474 degrees; co power +0.191 pp; co phase -0.080 degrees.
- fine400: running `refine_leakage_cells.py --grid 6.25 --duration 400 --shapes 75x262.5 87.5x250 100x262.5 --output .../fine400`, unified exec session 29316. No final fine-cell result as of the checkpoint. CPU process reports pid 43956; cross-process resource inspection is denied. Use the exec session, not an external PID, for progress.
- Fine 80 fs reference passed: T=.964895878, R=.035105281, energy closure 1.000001159, tail <3e-7. Main 400 fs fine solves have 34981 steps on 56x56x560 cells.
- PROVISIONAL whole-chip coarse-Jones check completed separately in provisional_optics/results.json. Useful 4um-disk energy LCP .58129246, RCP .50042674; co leakage .21614014. Original: .56795631, .48902738, .23027685. These are NOT final accepted design values.
- After fine400 completes: run cpu4_runner.py validate_leakage_additions.py. It writes validated_library.json using explicit energy, temporal, geometry-preserving mesh, and low-tail gates. If additions pass, run cpu4_runner.py finish_leakage_design.py, then cpu4_runner.py verify_leakage_design.py. These scripts are already saved and compile-checked, but have not been executed yet.
- finish_leakage_design.py preserves baseline, creates design/ geometry + all 9 synthetic tilt/polarization optical probes, reuses unchanged ideal references for design_edge_energy/, audits all 613 complete apertures, and writes FINAL_REPORT.md/FINAL_RESULTS.json/before_after.png.
- Never promote provisional results if finer checks fail. Keep material and all-chip coupling limitations explicit. Fine duration is not doubled; acceptance includes a low-tail screen, not a claim of full asymptotic convergence.
- Original co pupil leakage was algebraically decomposed: .00001865 from amplitude mismatch, .23036327 from retardance; see retardance_diagnosis.json.

## Iteration closed

All planned screen/long/fine runs completed. Final qualified selection and mapping are in validated_library.json; coefficient+weight signature matches the propagated design. See FINAL_REPORT.md and FINAL_VERIFICATION.json. No jobs remain running.
