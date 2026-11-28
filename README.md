# DH-PSF metasurface: dual-channel double-helix wavefront sensor at 532 nm

A simulation study of a SiNₓ nanopillar metasurface that works as a wavefront sensor. The chip is tiled
with 80 µm windows; each window is a small double-helix (DH-PSF) lens, so behind the chip every window
makes a pair of spots on the camera. The pair's position and rotation encode the local wavefront slope
and curvature. Left- and right-circular light (LCP, RCP) get two different phase masks from one physical
layout, using pillar size (propagation phase) and pillar rotation (geometric phase) together.

The design follows the published dual-channel DH-PSF sensor of Chu et al.,
[Nature Communications 17, 6347 (2026)](https://doi.org/10.1038/s41467-026-72887-7). This repository is an
independent reconstruction and extension: FDTDX unit-cell libraries, a rebuilt 1.44 mm chip, whole-chip
optical propagation, wavefront recovery, and material-index sensitivity.

**Status:** simulation only. Nothing here has been fabricated or measured. The chip layout is a
reconstruction from the paper's description, not the authors' GDS.

![How the DH-PSF wavefront sensor works](figures/dhpsf_how_it_works.png)

## Headline numbers (simulation)

| item | value |
|---|---|
| wavelength / pillars | 532 nm / SiNₓ, 1000 nm tall, pitch 350 nm, on silica |
| chip | 1439.9 µm square, 16,924,996 pillars, 80 µm windows (324 LCP + 289 RCP complete) |
| pillar library | 12 rectangular shapes, 75–125 nm × 200–250 nm, full Jones matrices from FDTDX at 12.5 nm |
| film index | n = 2.2 used for the chip; n = 2.0 cannot reach the needed ~180° retardance (best 126°) |
| circular conversion per shape | 67–99 % (see library figure) |
| light reaching the camera window | 95.1 % of incident (flat input, n = 2.2) |
| camera | 470 µm behind the chip, 1.67 µm pixels |
| ideal DH-PSF spot separation | LCP 7.94 µm, RCP 15.34 µm (phase-only main-lobe energy ~81 %) |
| wavefront recovery, no noise | defocus 4.1–4.9 nm RMS, astigmatism 5.2–6.4 nm RMS |
| wavefront recovery, 1000 e⁻ peak | defocus 5.3–5.9 nm RMS |
| index error n 2.20 → 2.25 | 19–27 nm RMS with the old reference image; back to ~baseline after recalibrating the flat reference |

![Zoom from the whole chip to individual pillars](figures/dhpsf_chip_zoom.png)

![The 12-shape pillar library](figures/dhpsf_library.png)

## Folders

```
docs/      SPEC.md: requirements and every design decision, with the numbers behind them
figures/   explanatory figures and the script that draws them
sim/       all simulation scripts and their results, one dated folder per study
```

`sim/` keeps the scripts next to the folders they read and write, as they were run: each script locates
its data with `Path(__file__).parent`. Run them from inside `sim/`.

## Main studies (`sim/`)

| study | folder(s) | what it shows |
|---|---|---|
| first unit cells, n = 2.0 | `run_unitcell.py`, `refine10/`, `candidate/` | good transmission but only 81–109° retardance |
| circular conversion candidates | `direct_circular/`, `fine_circular/` | 110 × 260 nm: 85.5 % converted, energy error 0.19 % |
| ideal phase masks | `ideal_dhpsf/` | target LCP/RCP phase per window, ideal spot pairs |
| material index n = 2.0 / 2.1 / 2.2 | `material_index_20261015/` | conversion rises with n; Meep and FDTDX agree within ~2 pp |
| n = 2.2 library | `library_n22_*` | 12 accepted shapes, time / energy / mesh checks |
| rotation, neighbours, leakage | `rotation_n22_20261022/`, `neighbor_*`, `leakage_search_20261015/`, `local_repairs*` | rotation screening, neighbour coupling, layout repairs |
| whole chip | `full_chip_n22_dx125_20261024/` | 16.9 M pillars, layout, camera images at 0°, 1°, 9.4° tilt |
| system validation | `system_validation_n22_20261024/` | wavefront recovery with and without camera noise |
| index sensitivity | `index_sensitivity_n22/` | n 2.20 → 2.25: error, recalibration, mesh check, noise |

Existing per-study figures, for example:
[whole-chip camera](sim/full_chip_n22_dx125_20261024/whole_chip_camera.png),
[material index](sim/material_index_20261015/index_comparison.png),
[calibration comparison](sim/index_sensitivity_n22/calibration_comparison.png),
[spot shift](sim/index_sensitivity_n22/simulated_spot_shift_comparison.png).

Python 3 with numpy, scipy and matplotlib. The FDTD scripts need [FDTDX](https://github.com/ymahlau/fdtdx)
(JAX); the Meep comparison used existing Meep results. Some scripts still contain the original absolute
path `C:\Users\User\Downloads\dhpsf_research\unitcell_sim`; change it if you run them elsewhere.
Figures: `python figures/dhpsf_figures.py` from the repository root.

## Not in this repository

- Large `.npz` arrays (2.4 GB: fields, pupils, camera stacks). Kept: the chip layout
  `sim/full_chip_n22_dx125_20261024/pillar_layout.npz`, the two ideal target phases and the 0° / 1° camera
  images used by the figures.
- The paper, its supplementary files, peer-review file, patent text, and data packages received from the
  authors, and comparison images that embed the paper's figures (all third-party).

## Documents

- [`docs/SPEC.md`](docs/SPEC.md): requirements and every design decision, with the numbers behind them
- [`sim/REPORT.md`](sim/REPORT.md), [`sim/CONTINUATION_REPORT.md`](sim/CONTINUATION_REPORT.md): early unit-cell reports
- [`sim/full_chip_n22_dx125_20261024/REPORT.md`](sim/full_chip_n22_dx125_20261024/REPORT.md): whole-chip run
- [`sim/index_sensitivity_n22/REPORT.md`](sim/index_sensitivity_n22/REPORT.md), [`SUMMARY_TH.md`](sim/index_sensitivity_n22/SUMMARY_TH.md): index sensitivity

## Next

Measure the real film n, k; repeat the whole-chip run with the 8.33 nm library; add angle-dependent
Jones data and neighbour coupling; and calibrate the flat reference image on a real chip.

## Related

- [metasurface](https://github.com/Sorrawit9/metasurface): four-channel full-Stokes metasurface polarization grating at 460.7 nm (TiO₂, RCWA + COMSOL)
