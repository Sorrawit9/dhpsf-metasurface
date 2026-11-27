# Local repair round 2

CPU affinity: four cores (0-3), enforced before JAX initialization.

Center pair: replace the 137.5 x 250 nm pillar at (0,0) micrometres with a 62.5 x 262.5 nm pillar. Rotation is selected for the two target channels.

Mean squared complex-field target error: 0.118776 -> 0.058054, a 51.12% reduction. Both circular inputs improve. All six baseline/candidate cases pass energy and settling criteria. Baseline L required 1600 fs; candidates passed at 400 fs. Baseline R reused the completed audit.

Export: ../repaired_layout_round2/pillar_layout.csv. Three changed pillars relative to the original draft; the previous two are preserved exactly.

Scope: periodic two-pillar Maxwell simulation at 12.5 nm grid with assumed lossless material indices. Error includes amplitude and phase. This is not a whole-lens efficiency or experimental validation. No new full-lens PSF run was performed in this round.
