# Material-assignment validation, 16 October 2026

The nine-shape library sweep is on hold. Five old-layout entries and a partial
sixth case are preserved in ../library_n22_fulljones_20261016/. They are not a
validated production library. No original n=2 chip or library was overwritten.

## Root-cause hypothesis and controlled probe

The old geometry builder passed one cell-centered epsilon array to all electric
components. In the local FDTDX convention Ex is at (i+1/2,j,k), Ey at
(i,j+1/2,k), and Ez at (i,j,k+1/2). The shared array fails component-appropriate
mirror invariance even for centered rectangular geometry.

`yee_material.py` averages **epsilon**, not inverse epsilon, across each
component's two transverse dual-cell directions, then inverts. xy neighbors are
periodic, z neighbors extend boundary material. This diagnostic implementation
is restricted to axis-aligned interfaces lying on voxel edges. It is not a
general rotated-interface subpixel algorithm. Bulk n stays 2.2 and no field
component is zeroed or projected. Maxwell update kernels were not changed.

Three material tests pass: constant material, staggered mirror invariance, and
non-wrapping z boundaries. The old shared map explicitly fails the mirror test.
A serialized checkpoint continuation also reproduces the ordinary forward
solve, with zero relative transmitted-flux difference in the 80 fs regression.

At 12.5 nm and 400 fs, square 200x200 nm relative cross amplitude falls from
0.00260049 with the old map to about 1.43e-16 with aligned component maps.
The 100x225 nm rectangle also falls to about 1.41e-16. These are symmetry
diagnostics, not long-time convergence or continuum-limit certifications.

## Required checks before a replacement library sweep

- Bare-interface energy error below 0.001 and Fresnel transmission error below 0.002.
- Relative cross amplitude below 1e-4 for aligned square/rectangle; square
  relative diagonal difference below 0.001.
- Target-frequency temporal changes below 0.005 absolute power and 2 degrees
  diagonal phase; per-input energy error below 0.005 at both compared times.
- Full Jones comparison at matched times on 12.5 and 350/42 nm grids, within
  0.02 absolute power and 5 degrees phase, with temporal convergence assessed.
- Independent circular-input field prediction from separate x/y runs.

Raw values are retained, including overshoots. Absolute end-field magnitude is
a separate diagnostic, not interchangeable with frequency-specific convergence.
Constant lossless n=2.2 remains a material hypothesis, not a measured film index.

## Commands and saved state

Use cpu8_runner.py for all simulations. The validation driver defaults to 400 fs
square and rectangle probes on 12.5 nm. It can continue saved complete states:

    cpu8_runner.py run_yee_validation.py --durations 400 800 1600
    cpu8_runner.py run_yee_validation.py --grid833 --case rect --durations 400 800 1600

Models always allocate a 6400 fs setup, so checkpoint source/detector schedules
remain compatible when extending the run. Per-axis checkpoints are saved in
each geometry folder. Actual progress and results are in dx125/STATUS.json,
dx833/STATUS.json, each geometry's SUMMARY.json and raw phasor NPZ snapshots.
