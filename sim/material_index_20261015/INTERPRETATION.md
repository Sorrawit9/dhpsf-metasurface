# Interpretation of the material-index test

PROVISIONAL_WITH_CONVERGENCE_FLAGS

| n | Shape (nm) | Fine converted / incident (%) | Converted / transmitted (%) | Retardance (deg) | Energy error (%) | Strict gates passed |
|---:|---|---:|---:|---:|---:|---|
| 2 | 100 x 250 | 77.948 | 79.130 | -125.636 | 0.0460 | False |
| 2.1 | 100 x 250 | 97.627 | 97.421 | -161.518 | 0.4676 | False |
| 2.2 | 100 x 225 | 100.694 | 99.796 | -174.848 | 1.0166 | False |

- The six-case screen holds each geometry fixed across n=2.0/2.1/2.2. These selected fine-grid cases use the best screened shape per higher index, so the selected-case graph changes both material and geometry.
- The strict tail gate uses an absolute maximum final E-field of 0.02; a failing tail flag is recorded separately from changes in the target-wavelength phasor power and phase.
- A high converted fraction of transmitted light indicates polarization conversion purity; it does not establish incident-normalized efficiency, temporal convergence or complete joint phase coverage.
- These are constant, lossless hypothetical material indices. No measured film dispersion or extinction coefficient is supplied.
- Original n=2 pupil and chip results remain unchanged.
- For one uniform deposited film, recompute the full library at the chosen common n. Do not append n=2.1/2.2 posts to the existing n=2 library and interpret the mixture as a single-material chip.

A raw percentage above 100 is numerical error, not physical gain. Values are not clipped to hide it.

Compare the controlled n change and retardance; do not identify the paper film index or replace the chip library from a single high-conversion post.
