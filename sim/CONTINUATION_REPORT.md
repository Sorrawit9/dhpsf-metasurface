# Continued metasurface simulations

## Outcome
Best directly checked candidate among these runs: 110 x 260 nm.
Converted circular-polarization incident power: 85.540%.
Total transmission: 99.721%; reflection: 0.471%.
Energy-balance deviation: 0.1917%.

## Direct circular-source validation
The two incident linear components use equal amplitude and a pi/2 source-phase difference. The measured incident Jones vector is checked for circularity. Output co/cross powers are found by projection onto the input polarization basis and its orthogonal circular basis, with total transmitted Poynting flux used for power normalization.

| Width x length (nm) | Grid (nm) | Duration (fs) | Cross (%) | Co (%) | T+R | Accepted |
|---|---:|---:|---:|---:|---:|---|
| 87.5 x 262.5 | 12.5 | 800 | 80.181 | 17.477 | 1.000170 | True |
| 112.5 x 262.5 | 12.5 | 1400 | 87.486 | 12.504 | 1.004575 | False |
| 110 x 260 | 10 | 1400 | 85.540 | 14.181 | 1.001917 | True |

## Duration checks
Acceptance requires energy-balance error below 0.5%, and (when a longer run is available) converted-power drift below 0.5 percentage points. A short-run high-efficiency estimate is not enough.
- 112.5 x 262.5 nm: 800 to 1400 fs; converted power changed by 0.561 percentage points. Energy pass=True; duration pass=False.
- 110 x 260 nm: 500 to 1400 fs; converted power changed by -0.442 percentage points. Energy pass=True; duration pass=True.

## Ideal phase-mask reference
Independent scalar Fourier propagation using the published vortex-phase model and a clear circular pupil, with radius 40 um and focal length 470 um.
Main lobes are connected regions above 5% of the global intensity peak. Their separation uses geometric centroids. Energy fraction is an ideal phase-only quantity and excludes nanopillar losses.
Target phase arrays are saved as ideal_dhpsf/LCP_target_phase.npz and RCP_target_phase.npz.
- LCP target: 7.942 um separation; 81.576% main-lobe energy.
- RCP target: 15.338 um separation; 81.092% main-lobe energy.

## Limits and next step
- Assumed lossless film indices, normal incidence, one periodic unit cell.
- Local finite candidate search; not a proven global optimum.
- 110x260 at 10 nm is a nearby design, not a same-geometry mesh convergence test.
- No full physical lens, decoder, fabrication layout, or phase-coverage library yet.
- High conversion at one geometry does not provide all propagation phases needed for the dual-channel lens. Next work must measure phase coverage while maintaining useful conversion, then map both target phase masks onto the resulting structures.

Sources: https://www.nature.com/articles/s41467-026-72887-7 and the downloaded Supplementary Note 1 in ../supplementary.pdf.
