# Simulation-derived dual DH-PSF layout

Single radius-40 µm aperture: 41,073 pillars; pitch 350 nm; height 1000 nm; wavelength 532 nm; focal length 470 µm.

The same pillar set implements both circular-polarization targets. Geometry minimizes combined complex-field error; rotation is solved analytically. Cross coefficient is (tx−ty)/2, co coefficient is (tx+ty)/2, referenced to the bare substrate. Geometry-swap degeneracy makes phase coverage modulo 180° sufficient.

| Channel | RMS phase error | Cross transmission | Energy in fixed ideal main lobes / incident | Lobe spacing |
|---|---:|---:|---:|---:|
| LCP | 7.51° | 75.31% | 60.15% | 7.932 µm |
| RCP | 7.51° | 75.31% | 59.88% | 15.357 µm |

Efficiency uses cross-polarization energy inside the ideal mask’s two connected regions above 5% peak, divided by incident aperture power. This fixed reference metric is reported separately from thresholding the mapped PSF itself in results.json. The figure includes co-polarization leakage for an unfiltered detector.

Response library: FDTDX on CPU; mesh spacings 12.5 nm and 10 nm. A candidate must have |T+R−1| < 0.5% on both principal axes to be included. Simulation durations and any long-run overrides are recorded in results.json. The 110×260 nm circular run changed cross phase by 0.827° between 500 and 1400 fs; one independent circular/linear check at 87.5×262.5 nm differed by 0.315°. These spot checks do not establish convergence of every library entry.

Verification: Analytic rotation checked against brute-force search; exact-target identity and FFT Parseval passed.

Limitations:
- Assumed lossless n(SiNx)=2 and n(silica)=1.46.
- Periodic-cell responses; neighbor coupling and rotated-cell scattering not simulated.
- Energy closure is not a finite-duration phase convergence test.
- Single aperture only; CMOS sampling, sensor array and decoder not implemented.
