# Periodic neighbor and rotation check

Two 700 × 700 nm periodic supercells containing four pillars were simulated in FDTDX. The uniform control contains four 75 × 250 nm pillars. The mixed patch was extracted from the generated lens near x=−14.7 µm, y=0, selected for strong contrast within a restricted nonresonant subset. Height=1000 nm, pitch=350 nm, wavelength=532 nm; assumed lossless n(SiNx)=2 and n(silica)=1.46.

Comparison uses the normal transmitted (zeroth diffraction) order and its complex cross-polarization coefficient. The Jones prediction is the coherent average of the four local cross coefficients with their rotations. Other orders are allowed by the enlarged periodicity; their power is not counted as normal-order conversion.

| Case | Jones cross power | FDTDX cross power | Phase difference | Total T | Other transmitted orders | T+R−1 |
|---|---:|---:|---:|---:|---:|---:|
| uniform_control | 64.601% | 64.617% | -0.425° | 97.616% | 0.000% | -0.001% |
| mixed | 57.205% | 55.577% | -2.159° | 97.756% | 3.048% | -0.008% |

Checks: unrotated odd/even geometry rasters exactly match the original unit-cell implementation; uniform-control energy closure and complex Jones response pass; electric-field modal power and normal-order Poynting flux agree within 0.5 percentage points.

Interpretation limits: the mixed discrepancy includes local interaction, pillar rotation on a Cartesian grid, and repeated-supercell diffraction. It does not isolate neighbor coupling alone, and cannot be converted directly into a corrected whole-lens efficiency. A periodic four-pillar patch also does not represent all neighborhoods of the 41,073-pillar lens. Finite-duration phase convergence and finer rotated-geometry meshes are not established by this test. The prior ≈60% main-lobe result remains a local Jones/Fresnel estimate.
