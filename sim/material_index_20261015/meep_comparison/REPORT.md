# Meep / FDTDX material-index comparison

Both plots use existing data; no new FDTD was run.

| n | Geometry (nm) | Meep 12.5 nm (%) | FDTDX 12.5 nm / 400 fs (%) | Difference (pp) | Meep settled |
|---:|---|---:|---:|---:|---|
| 2 | 100 x 250 | 77.265 | 78.638 | +1.373 | True |
| 2 | 100 x 225 | 60.391 | 61.740 | +1.349 | True |
| 2.1 | 100 x 250 | 96.495 | 97.116 | +0.621 | False |
| 2.1 | 100 x 225 | 83.058 | 85.340 | +2.283 | True |
| 2.2 | 100 x 250 | 89.908 | 87.920 | -1.988 | True |
| 2.2 | 100 x 225 | 99.377 | 98.689 | -0.688 | True |

- The matched-grid panel holds geometry and n fixed. Simulation duration, illumination direction, source pulse and solver implementation are not identical.
- Meep uses linear-axis runs combined with power-normalized Jones amplitudes; FDTDX uses direct circular incidence with flux-normalized decomposition.
- The supplied Meep flag is not a fresh convergence test. FDTDX cases have unresolved strict settling/energy/mesh criteria.
- The grid panel uses 8.33 nm Meep and 6.25 nm FDTDX where available; these are not the same fine grid.
- Raw FDTDX n=2.2 fine conversion 100.694% is numerical error and is deliberately not clipped.
- Meep n=2.2 fine 100 x 225 nm uses approximately 4803 fs AFTER the pulse ends for the y-axis run; FDTDX fine uses 400 fs TOTAL.
- Agreement of some raw scalar outputs does not establish solver equivalence or physical whole-chip efficiency.
