# Enlarged-neighborhood validation

Three physical-orientation 2x2 patches from the lens layout. Before/after the recent edge repairs, both circular inputs, 12.5 nm grid, CPU4. Twelve actual Maxwell cases; no pair data substituted.

| Site | Before squared field error | After | Reduction | Both-input acceptance |
|---|---:|---:|---:|---|
| edge_left | 0.276943 | 0.178411 | 35.58% | Supported |
| edge_top | 0.278817 | 0.149890 | 46.24% | Supported |
| edge_right | 0.225665 | 0.164350 | 27.17% | Supported |

Accepted recent sites: edge_left, edge_right, edge_top. Screened export contains 6 changes from the original; previous three center/middle changes remain pair-only validated.

Acceptance requires energy closure within 0.5%, settled-field screening (tail below 0.02 or two energy-valid windows with phase drift below one degree and cross-power drift below 0.5 percentage points), reduced mean squared target field error, and no worse individual circular channel.

The screened layout was rerun through 30 cross-polarized and 30 unfiltered-intensity local Jones/Fresnel probes. Curvature retains two tracked lobes in all 16 curvature probes; tilt tracking residual below 0.2 micrometres. This is a forward-model check using isolated-cell coefficients, not a full-lens Maxwell or experimental efficiency measurement.

The patches repeat periodically. A single 2x2 placement around each repair does not establish behavior with every surrounding neighbor or with a finite lens edge. Material indices are assumed lossless values; mesh/rotation staircasing remains. No detector pixel integration, noise or decoder.

Screened layout: ../repaired_layout_2x2_screened/pillar_layout.csv. Results and raw fields remain in this folder.
