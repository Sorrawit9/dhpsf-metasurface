# Gaussian noise and simultaneous LP recovery

Latest full-chip common Jones pupil + coherent ASM, co-polar leakage included, 1.67 um pixels.

Independent additive Gaussian pixel noise, clipped to [0,255], continuous gray levels without quantization. Clean flat frame peak=200, sigma=0/2/10. Fixed exposure per input mode.

| Input phase | Illumination | Readout | Noise sigma (%) | Repeats | Mean OPD RMS (nm) | Range (nm) | Failed fits |
|---|---|---|---:|---:|---:|---|---:|
| defocus | LCP | LCP | 0 | 1 | 4.477 | 4.477--4.477 | 0 |
| defocus | LCP | LCP | 1 | 3 | 4.670 | 4.596--4.796 | 0 |
| defocus | LCP | LCP | 5 | 3 | 7.783 | 7.626--7.918 | 0 |
| defocus | LP | LCP | 0 | 1 | 6.864 | 6.864--6.864 | 0 |
| defocus | LP | LCP | 1 | 3 | 7.018 | 6.838--7.326 | 0 |
| defocus | LP | LCP | 5 | 3 | 9.524 | 8.665--10.728 | 0 |
| defocus | LP | RCP | 0 | 1 | 4.583 | 4.583--4.583 | 0 |
| defocus | LP | RCP | 1 | 3 | 4.540 | 4.116--5.270 | 0 |
| defocus | LP | RCP | 5 | 3 | 7.515 | 6.037--10.364 | 0 |
| defocus | RCP | RCP | 0 | 1 | 3.933 | 3.933--3.933 | 0 |
| defocus | RCP | RCP | 1 | 3 | 3.935 | 3.749--4.204 | 0 |
| defocus | RCP | RCP | 5 | 3 | 6.918 | 6.083--8.495 | 0 |
| tilt_xy | LP | LCP | 0 | 1 | 22.216 | 22.216--22.216 | 0 |
| tilt_xy | LP | RCP | 0 | 1 | 20.752 | 20.752--20.752 | 0 |

LP cameras were formed with coherent co/cross interference within each output polarization, not by averaging LCP/RCP intensity frames.

Only piston removed. No failed readouts excluded from phase error metrics. High image residual counts are recorded separately in results.json. The 0.03 image-residual flag comes from the noiseless quality screen and is commonly exceeded when 5% noise is deliberately added; this does not itself imply optimizer failure or incorrect spot identity.

## Limits
- Only defocus R=100 mm has a noise sweep, 3 random seeds at each nonzero noise level; LP tilt x=0.5/y=-0.25 deg tested without noise.
- Known layout and channel labels, +/-8 um translation window; no blind channel classification or large-displacement spot assignment.
- Noise is an illustrative gray-level model, not measured camera photon/read/full-well calibration.
- Each illumination mode is scaled to a flat-reference peak of 200 gray levels; comparisons equalize peak signal, not incident photon budget.
- No Maxwell all-post coupling, physical oblique-angle library, glass/adhesive stack or experimental calibration.
- LP probes use the same input wavefront in both circular components; independent vector-wavefront recovery is not tested.
- Reference is clean; reference-image noise and calibration drift are not tested.
