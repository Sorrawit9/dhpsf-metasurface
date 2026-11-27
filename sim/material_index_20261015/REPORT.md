# Controlled material-index test

| n | Shape (nm) | Converted incident power (%) | Co power (%) | Retardance (deg) | Screen pass |
|---:|---|---:|---:|---:|---|
| 2 | 100 x 250 | 78.638 | 19.886 | -126.607 | False |
| 2 | 100 x 225 | 61.740 | 36.267 | -105.065 | True |
| 2.1 | 100 x 250 | 97.116 | 2.285 | -162.562 | False |
| 2.1 | 100 x 225 | 85.340 | 14.113 | -135.741 | False |
| 2.2 | 100 x 250 | 87.920 | 1.504 | 166.643 | False |
| 2.2 | 100 x 225 | 98.689 | 0.021 | -178.449 | False |

## Selected validation

| n | Shape | Fine converted power (%) | Time check | Mesh check | Accepted |
|---:|---|---:|---|---|---|
| 2 | 100 x 250 | 77.948 | False | False | False |
| 2.1 | 100 x 250 | 97.627 | False | False | False |
| 2.2 | 100 x 225 | 100.694 | False | False | False |

## Limits
- Three lossless constant indices are hypotheses, not measurements of the paper film.
- Two fixed geometries only; not a full geometry library or material optimization.
- Fine grid has one 400 fs duration and an end-field screen, with temporal doubling checked on coarse grid only.
- Circular source from silica into air; compare Meep only after matching direction, conventions and flux normalization.
- Unit-cell conversion is not whole-chip useful-light efficiency; existing n=2 chip/library was not modified.
