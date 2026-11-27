# Exploratory FDTDX nanopillar simulation

This is a periodic unit-cell calculation, not a DH-PSF lens or fabrication-qualified design.
Incident wave travels from silica into air. Pillar height 1000 nm; pitch 350 nm; wavelength 532 nm.
Lossless n(SiNx)=2.00 and n(silica)=1.46 are assumptions, not measured film optical constants.
The input is x-linear polarization. A swapped unrotated geometry gives the other principal-axis response by symmetry.
Transmission phase is referenced to the bare substrate at the identical output plane. Reflection is obtained by subtracting homogeneous-reference upstream complex fields.

Bare-interface analytic Fresnel T: 0.965034; FDTD at 10 nm: 0.964675.

| Width x × y (nm) | Grid (nm) | Tx | Ty | Retardance | Circular cross power | Max energy error |
|---|---:|---:|---:|---:|---:|---:|
| 100 × 200 | 10 | 0.98755 | 0.98266 | 81.01 deg | 0.41559 | 0.000383 |
| 75 × 250 | 12.5 | 0.97398 | 0.97827 | 108.89 deg | 0.64601 | 0.000126 |

## Interpretation
- Sample geometries transmit well, but do not meet the approximately 180-degree principal-axis retardance needed for efficient half-wave polarization conversion.
- Circular powers are derived from the simulated principal-axis complex zeroth-order amplitudes. They have not been independently checked with a circularly polarized source.
- Grid and duration sensitivity were checked, but no fully converged optimization was performed.
- 250 × 150 and 200 × 200 nm samples failed the 240 fs energy-balance check; do not use those results as library entries.
- Extending the 200 × 200 nm coarse-grid run to 1200 fs greatly changed T and reduced energy error, consistent with long-lived fields. More convergence work is required for these resonant samples.
- A full dual-channel design needs a range of usable propagation phases, measured optical constants, rotation validation, and neighboring-cell validation.

## Reproduction
Run run_unitcell.py using the existing fdtdx-metalens virtual environment. CLI supports --grid, --duration, --shapes, and --output.
Original sample: --grid 25 12.5 --duration 240 --all-shapes
Refinement: --grid 10 --duration 160 --shapes 100x200 200x100 --output refine10
Additional candidate: --grid 12.5 --duration 240 --shapes 75x250 250x75 --output candidate
No existing solver files were modified.
