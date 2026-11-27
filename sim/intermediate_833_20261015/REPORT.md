# Matched-time fine-grid check

| Total ps | Grid nm | Cross (%) | T+R (%) | Converted phase (deg) |
|---:|---:|---:|---:|---:|
| 0.4 | 12.5 | 98.68913 | 98.79931 | 129.62443 |
| 0.4 | 8.33333 | 100.73514 | 100.92995 | 127.74091 |
| 0.8 | 12.5 | 100.17175 | 100.27898 | 129.61492 |
| 0.8 | 8.33333 | 100.02584 | 100.26487 | 127.63191 |
| 1.6 | 12.5 | 99.94604 | 100.05653 | 129.67030 |
| 1.6 | 8.33333 | 99.64297 | 99.87888 | 127.63175 |

{
  "max_power_change": 0.0038293795116959295,
  "phase_change_deg": 0.00016144233984505263,
  "energy_gate": true,
  "passed": true
}
{
  "max_power_change": 0.003030701290595905,
  "phase_change_deg": 2.0385524165193374,
  "passed": true
}

Only two meshes; this is a mesh-sensitivity check, not a continuum-limit proof.
Constant lossless n=2.2 is assumed, not measured.
Temporal criteria concern target-frequency observables; residual-field decay remains a separate diagnostic.
Single unit cell, not whole-chip efficiency. No production library or chip changed.