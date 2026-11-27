# Noiseless wavefront recovery

Full chip local Jones + ASM, 1.67 um pixel integration; separate LCP/RCP inputs, normal-incidence reference template translation, least-squares gradient integration.

Piston is removed; tilt and curvature are retained.

| Input | Channel | Phase RMS error (rad) | OPD RMS (nm) | Failed fits |
|---|---|---:|---:|---:|
| flat_control | LCP | 0.00000 | 0.000 | 0 |
| flat_control | RCP | 0.00000 | 0.000 | 0 |
| tilt_xy | LCP | 0.25973 | 21.991 | 0 |
| tilt_xy | RCP | 0.24482 | 20.729 | 0 |
| defocus | LCP | 0.05288 | 4.477 | 0 |
| defocus | RCP | 0.04645 | 3.933 | 0 |
| astigmatism | LCP | 0.07184 | 6.083 | 0 |
| astigmatism | RCP | 0.06359 | 5.384 | 0 |
| sinusoidal | LCP | 0.02070 | 1.753 | 0 |
| sinusoidal | RCP | 0.01821 | 1.542 | 0 |

## Limits
- No detector noise, blind PSF identity classification, simultaneous LP decoding or original-paper decoder.
- Normal-incidence post responses fixed; no all-post Maxwell, angular material response or glass/adhesive stack.
- Truth assessed at complete subaperture centres; subaperture averaging and finite sampling remain part of error.
- Known aperture identities, bounded shift search +/-8 um; not a +/-9.4 degree dynamic-range test.
- Synthetic reference calibration on the same physical model is optimistic relative to experimental calibration.

## Input definitions
- tilt_xy: Synthetic phase slope equivalent to x=+0.5 deg, y=-0.25 deg in air
- defocus: Quadratic phase k*(x*x+y*y)/(2*R), R=100 mm
- astigmatism: Phase 8*(x*x-y*y)/(720 um)^2 rad
- sinusoidal: Phase 3*cos(2*pi*x/1440 um)*cos(2*pi*y/1440 um) rad

## Decoder regression
Initial sparse translation seeds sometimes aligned only one lobe in the LCP defocus case. This was reproduced with independent analytic two-Gaussian images and fixed by full-image cross-correlation initialization. Initial results are retained in initial_sparse_seed_results.json; final results use the corrected decoder for every case.

Numerical verification: all 10 readouts recomputed from measured shifts, all phase RMS metrics reproduced, no failed/bound fits, and maximum per-patch peak-normalized RMS below the operational 0.03 image-quality flag. This is not an experimental accuracy specification.

The flat control compares the identical reference exposure to itself; its zero error is a consistency check, not evidence of real-device zero error.
