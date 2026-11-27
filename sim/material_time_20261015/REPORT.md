# Temporal convergence diagnostic

Durations are total FDTDX time, not time after source ends.

| Total ps | Cross (%) | T + R (%) | Converted phase (deg) | Final max E |
|---:|---:|---:|---:|---:|
| 0.4 | 98.68913 | 98.79931 | 129.62443 | 0.069762 |
| 0.8 | 100.17175 | 100.27898 | 129.61492 | 0.109274 |
| 1.6 | 99.94604 | 100.05653 | 129.67030 | 0.078012 |
| 3.2 | 99.84275 | 99.94536 | 129.59751 | 0.003999 |
| 6.4 | 99.85749 | 99.96157 | 129.61453 | 0.028988 |

{
  "max_power_change": 0.00014741839251453115,
  "phase_change_deg": 0.017014500412358302,
  "target_frequency_stable": true,
  "energy_gate": true,
  "legacy_tail_gate": false,
  "all_gates_pass": false
}

Time convergence at one grid does not establish mesh convergence.
Raw values above unity are numerical overshoot, not physical efficiency.
Meep comparison has different propagation direction and after-source time origin.
Absolute final-field maximum is not Meep normalized probe squared-field decay.
Assumed constant n=2.2 is not a measured film index; no existing chip/library changed.