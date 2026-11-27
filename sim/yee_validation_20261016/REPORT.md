# Representative material-layout validation

Ready for a new trial sweep: True
Old layout and old five-entry trial are retired; they were not overwritten.

{
  "ready_for_library_sweep": true,
  "material_layout": "electric_yee_dual_average_v1",
  "status": "PASS_REPRESENTATIVE_CHECKS",
  "reference_checks": [
    {
      "grid": "dx125",
      "energy_error": 1.016054309355141e-06,
      "fresnel_error": 0.000559514127929206,
      "passed": true
    },
    {
      "grid": "dx125",
      "energy_error": 5.664413627037845e-07,
      "fresnel_error": 0.0005591781609584068,
      "passed": true
    },
    {
      "grid": "dx833",
      "energy_error": 8.93562407733306e-07,
      "fresnel_error": 0.0002469275422140038,
      "passed": true
    },
    {
      "grid": "dx833",
      "energy_error": 1.3230984954315517e-06,
      "fresnel_error": 0.0002465506067000911,
      "passed": true
    }
  ],
  "time_checks": [
    {
      "max_power_change": 0.0007438508818019551,
      "max_phase_change_deg": 0.033387050777690774,
      "grid": "dx125",
      "shape_nm": [
        200,
        200
      ],
      "axis_energy_pass": true,
      "symmetry_pass": true,
      "final_no_power_overshoot": true,
      "passed": true
    },
    {
      "max_power_change": 0.0005577181657404617,
      "max_phase_change_deg": 0.23589789404996964,
      "grid": "dx125",
      "shape_nm": [
        100,
        225
      ],
      "axis_energy_pass": true,
      "symmetry_pass": true,
      "final_no_power_overshoot": true,
      "passed": true
    },
    {
      "max_power_change": 0.004963412752351792,
      "max_phase_change_deg": 0.24082635511274475,
      "grid": "dx833",
      "shape_nm": [
        100,
        225
      ],
      "axis_energy_pass": true,
      "symmetry_pass": true,
      "final_no_power_overshoot": true,
      "passed": true
    }
  ],
  "mesh_check": {
    "max_power_change": 0.0038258615616757474,
    "max_phase_change_deg": 1.3854641840046327,
    "passed": true
  },
  "linearity_check": {
    "relative_mean_field_error": 5.314762018752983e-05,
    "threshold": 0.001,
    "passed": true,
    "duration_fs": 800,
    "material_layout": "Electric-component Yee aligned",
    "note": "Linear x/y runs predict an independent circular-input run; unchanged homogeneous silica incident reference."
  },
  "material_checks": [
    {
      "grid": "dx125",
      "shape_nm": [
        200,
        200
      ],
      "material_mirror_defect": 0.0,
      "geometry_sizes_nm": [
        200.0,
        200.0,
        1000.0
      ]
    },
    {
      "grid": "dx125",
      "shape_nm": [
        100,
        225
      ],
      "material_mirror_defect": 0.0,
      "geometry_sizes_nm": [
        100.0,
        225.0,
        1000.0
      ]
    },
    {
      "grid": "dx833",
      "shape_nm": [
        100,
        225
      ],
      "material_mirror_defect": 0.0,
      "geometry_sizes_nm": [
        100.0,
        225.00000000000003,
        1000.0000000000001
      ]
    }
  ],
  "raw_matrix_snapshots_verified": 9,
  "raw_input_snapshots_verified": 18,
  "scope": "Representative cells only; other geometries need their own temporal/energy screens. n=2.2 remains assumed."
}