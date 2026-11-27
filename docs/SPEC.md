# DH-PSF metasurface: requirements and design decisions

All numbers are from simulation. Nothing has been fabricated or measured. Film indices are lossless
constants chosen as hypotheses (SiNₓ n = 2.0, 2.1 or 2.2; silica n = 1.46), not measured values.

## Requirements (from the published sensor)

| item | requirement |
|---|---|
| function | wavefront sensor: an array of 80 µm double-helix (DH-PSF) lenslets, each giving a spot pair on a camera |
| channels | two circular channels (LCP, RCP) with different DH-PSF phase masks, written by one physical layout |
| wavelength | 532 nm |
| structure | SiNₓ rectangular pillars, 1000 nm tall, pitch 350 nm, on silica |
| chip | ~1.44 mm square, camera 470 µm behind the chip, 1.67 µm pixels |
| per-pillar response | near half-wave plate (≈ 180° retardance) so circular light is converted efficiently, with a range of propagation phases |

## Design history

| stage | what changed | main result | folder |
|---|---|---|---|
| unit cell, n = 2.0 | first FDTDX periodic cells, linear input | transmission ~0.97–0.99 but retardance only 81–109° | `sim/refine10/`, `sim/candidate/` |
| circular candidates | direct circular source, local search | 110 × 260 nm: 85.5 % converted, T 99.7 %, energy error 0.19 % | `sim/direct_circular/`, `sim/fine_circular/` |
| ideal masks | scalar phase-only DH-PSF per window | LCP pair 7.94 µm, RCP 15.34 µm, main-lobe energy ~81 % | `sim/ideal_dhpsf/` |
| material index | same two shapes at n = 2.0, 2.1, 2.2; Meep cross-check | n = 2.0 tops out at 126° retardance; n = 2.1–2.2 reach 136–178° | `sim/material_index_20261015/` |
| n = 2.2 library | 12 shapes with full Jones matrices, time / energy / mesh checks | 67–99 % circular conversion; all 12 pass the 12.5 nm gates | `sim/library_n22_*` |
| layout checks | rotation, neighbours, leakage, local repairs | rotation screened at three angles; repairs of leaking sites | `sim/rotation_n22_20261022/`, `sim/neighbor_*`, `sim/local_repairs*` |
| whole chip | 16.9 M pillars, one shape and angle per site for both channels | 95.1 % of incident light reaches the camera window | `sim/full_chip_n22_dx125_20261024/` |
| system | wavefront recovery from simulated camera images | defocus 4.1–4.9 nm RMS, astigmatism 5.2–6.4 nm RMS (no noise) | `sim/system_validation_n22_20261024/` |
| index sensitivity | n 2.20 → 2.25 on the same layout | 19–27 nm RMS error with the old reference; ~baseline after recalibration | `sim/index_sensitivity_n22/` |

## Decisions

### Film index n = 2.2 for the chip

At n = 2.0 the best tested shape reaches only about 126° retardance, so circular conversion stays near
62–79 %. At n = 2.1 and 2.2 the same shapes reach 136–178°. Meep and FDTDX agree within about 2 percentage
points on the matched 12.5 nm grid (`sim/material_index_20261015/meep_comparison/`). The chip therefore uses
an n = 2.2 library. This sets a requirement on the deposited film; it is not a measured property.

### One physical layout for both channels

Each site gets one shape and one rotation chosen to serve both the LCP and RCP target phases (propagation
phase from size, geometric phase from angle). The mapping is checked against brute force on samples.

### Local periodic approximation, then whole-chip propagation

Each pillar's response comes from its periodic unit cell (12.5 nm FDTDX, normal incidence). The whole chip
is propagated with full Jones matrices and a scalar angular-spectrum method to the camera, then integrated
over 1.67 µm pixels. Neighbour coupling across different shapes and angle-dependent response are not
included; a tilt is imposed as a phase ramp.

### Calibrate the flat reference on the real chip

Changing n from 2.20 to 2.25 changes each shape's complex response differently (e.g. 100 × 225 nm: cross
power −27 pp, phase +35°). With the nominal reference image the recovered wavefront error rises to
19–27 nm RMS in the LP channels; the error is almost entirely a fixed spatial bias (correlation 0.99 with
the flat-input error map). Recalibrating the flat reference brings it back near baseline, except a
+1.1 nm residual in LP → LCP defocus that is not yet explained. Decision: the instrument must be calibrated
with a flat wavefront on the real chip, per polarization state.

## Open items

| item | status |
|---|---|
| measured SiNₓ film n, k and dispersion | not in the model |
| whole chip with the 8.33 nm library | 12.5 nm library used; 8.33 nm checks show up to ~12 % change in the index-induced Jones change for one shape |
| neighbour coupling, angle-dependent Jones data | not included |
| LP → LCP defocus +1.1 nm residual after recalibration | unexplained |
| low-light behaviour | at 100 e⁻ peak almost all spot fits are flagged high-residual |
| original GDS | not available; layout is reconstructed |
