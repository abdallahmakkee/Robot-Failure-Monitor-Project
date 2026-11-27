# E24: gripper features for every model (real arm, development data only)

Pre-registered in experiments/analysis_plan.md (E24) before running. Same pipeline as task 02 and E21; only LR and RF are new, with E21's 8 gripper features. Operating point: 10% false alarms (thresholds from validation folds only). Class balance chosen on validation folds: {'logreg': 'weights', 'rf': 'weights'}. Best rule per time (validation): {2: 'R11', 4: 'S1', 5: 'R1', 6: 'R10', 8: 'R10'}. 'Matches' = lower 95% bound >= -5 points.

## Detection and false alarms

| t | model | n_test | detection_fa10 | detection_ci_low | detection_ci_high | false_alarm_rate | fa_ci_low | fa_ci_high | false_alarms_per_hour | roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | M3_gbt_grip | 1346 | 0.195 | 0.171 | 0.219 | 0.102 | 0.073 | 0.137 | 29.211 | 0.62 |
| 2 | R11 | 1346 | 0.173 | 0.15 | 0.196 | 0.147 | 0.114 | 0.185 | 41.842 | 0.507 |
| 2 | M1_logreg | 1346 | 0.158 | 0.135 | 0.181 | 0.1 | 0.07 | 0.131 | 28.421 | 0.572 |
| 2 | M1_logreg_grip | 1346 | 0.158 | 0.136 | 0.182 | 0.102 | 0.075 | 0.134 | 29.211 | 0.572 |
| 2 | M2_rf_grip | 1346 | 0.141 | 0.119 | 0.163 | 0.116 | 0.086 | 0.15 | 33.158 | 0.592 |
| 2 | M2_rf | 1346 | 0.097 | 0.079 | 0.117 | 0.086 | 0.058 | 0.117 | 24.474 | 0.615 |
| 4 | M1_logreg | 1346 | 0.285 | 0.258 | 0.316 | 0.058 | 0.036 | 0.082 | 16.579 | 0.67 |
| 4 | M3_gbt_grip | 1346 | 0.284 | 0.258 | 0.314 | 0.094 | 0.065 | 0.124 | 26.842 | 0.665 |
| 4 | M1_logreg_grip | 1346 | 0.283 | 0.256 | 0.313 | 0.058 | 0.035 | 0.083 | 16.579 | 0.668 |
| 4 | S1 | 1346 | 0.278 | 0.25 | 0.307 | 0.089 | 0.059 | 0.12 | 25.263 | 0.663 |
| 4 | M2_rf | 1346 | 0.202 | 0.177 | 0.23 | 0.064 | 0.039 | 0.09 | 18.158 | 0.706 |
| 4 | M2_rf_grip | 1346 | 0.178 | 0.154 | 0.201 | 0.05 | 0.029 | 0.071 | 14.211 | 0.677 |
| 5 | M3_gbt_grip | 1345 | 0.458 | 0.426 | 0.491 | 0.133 | 0.098 | 0.168 | 38.0 | 0.753 |
| 5 | R1 | 1345 | 0.402 | 0.371 | 0.432 | 0.1 | 0.071 | 0.134 | 28.5 | 0.62 |
| 5 | M1_logreg | 1345 | 0.368 | 0.337 | 0.398 | 0.089 | 0.062 | 0.117 | 25.333 | 0.73 |
| 5 | M2_rf | 1345 | 0.346 | 0.318 | 0.376 | 0.117 | 0.084 | 0.15 | 33.25 | 0.745 |
| 5 | M2_rf_grip | 1345 | 0.333 | 0.305 | 0.362 | 0.128 | 0.095 | 0.164 | 36.417 | 0.749 |
| 5 | M1_logreg_grip | 1345 | 0.33 | 0.303 | 0.358 | 0.103 | 0.072 | 0.136 | 29.292 | 0.716 |
| 6 | M2_rf_grip | 1336 | 0.525 | 0.495 | 0.557 | 0.123 | 0.087 | 0.158 | 34.915 | 0.798 |
| 6 | M3_gbt_grip | 1336 | 0.462 | 0.43 | 0.494 | 0.148 | 0.111 | 0.184 | 42.222 | 0.761 |
| 6 | M2_rf | 1336 | 0.403 | 0.371 | 0.431 | 0.1 | 0.07 | 0.132 | 28.419 | 0.795 |
| 6 | M1_logreg_grip | 1336 | 0.385 | 0.356 | 0.413 | 0.068 | 0.043 | 0.096 | 19.487 | 0.781 |
| 6 | M1_logreg | 1336 | 0.342 | 0.314 | 0.369 | 0.063 | 0.039 | 0.09 | 17.863 | 0.764 |
| 6 | R10 | 1336 | 0.327 | 0.297 | 0.356 | 0.128 | 0.094 | 0.164 | 36.538 | 0.689 |
| 8 | M2_rf | 1278 | 0.381 | 0.352 | 0.413 | 0.097 | 0.065 | 0.133 | 27.642 | 0.776 |
| 8 | M3_gbt_grip | 1278 | 0.374 | 0.344 | 0.406 | 0.084 | 0.054 | 0.113 | 23.829 | 0.77 |
| 8 | R10 | 1278 | 0.359 | 0.331 | 0.389 | 0.11 | 0.075 | 0.147 | 31.455 | 0.643 |
| 8 | M2_rf_grip | 1278 | 0.346 | 0.314 | 0.378 | 0.09 | 0.06 | 0.122 | 25.736 | 0.777 |
| 8 | M1_logreg | 1278 | 0.338 | 0.31 | 0.367 | 0.06 | 0.033 | 0.09 | 17.157 | 0.756 |
| 8 | M1_logreg_grip | 1278 | 0.335 | 0.306 | 0.368 | 0.07 | 0.044 | 0.099 | 20.017 | 0.768 |

## Paired comparisons (same attempts, detection at fa10)

| t | question | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict | matches |
|---|---|---|---|---|---|---|---|
| 2 | Q1: gain from the features | M1_logreg_grip - M1_logreg | 0.0 | -0.006 | 0.006 | no clear difference | True |
| 2 | Q1: gain from the features | M2_rf_grip - M2_rf | 0.044 | 0.026 | 0.062 | M2_rf_grip beats M2_rf | True |
| 2 | Q2: gripper ladder | M3_gbt_grip - M1_logreg_grip | 0.037 | 0.016 | 0.057 | M3_gbt_grip beats M1_logreg_grip | True |
| 2 | Q2: gripper ladder | M3_gbt_grip - M2_rf_grip | 0.054 | 0.032 | 0.076 | M3_gbt_grip clearly beats M2_rf_grip | True |
| 2 | Q2: gripper ladder | M2_rf_grip - M1_logreg_grip | -0.017 | -0.04 | 0.003 | no clear difference | True |
| 2 | vs best rule | M1_logreg_grip - R11 | -0.014 | -0.039 | 0.011 | no clear difference | True |
| 2 | vs best rule | M2_rf_grip - R11 | -0.031 | -0.058 | -0.002 | R11 beats M2_rf_grip | False |
| 2 | vs best rule | M3_gbt_grip - R11 | 0.022 | -0.004 | 0.05 | no clear difference | True |
| 4 | Q1: gain from the features | M1_logreg_grip - M1_logreg | -0.002 | -0.018 | 0.014 | no clear difference | True |
| 4 | Q1: gain from the features | M2_rf_grip - M2_rf | -0.024 | -0.043 | -0.007 | M2_rf beats M2_rf_grip | True |
| 4 | Q2: gripper ladder | M3_gbt_grip - M1_logreg_grip | 0.001 | -0.028 | 0.032 | no clear difference | True |
| 4 | Q2: gripper ladder | M3_gbt_grip - M2_rf_grip | 0.107 | 0.08 | 0.135 | M3_gbt_grip clearly beats M2_rf_grip | True |
| 4 | Q2: gripper ladder | M2_rf_grip - M1_logreg_grip | -0.106 | -0.136 | -0.078 | M1_logreg_grip beats M2_rf_grip | False |
| 4 | vs best rule | M1_logreg_grip - S1 | 0.005 | -0.025 | 0.033 | no clear difference | True |
| 4 | vs best rule | M2_rf_grip - S1 | -0.101 | -0.132 | -0.069 | S1 beats M2_rf_grip | False |
| 4 | vs best rule | M3_gbt_grip - S1 | 0.006 | -0.028 | 0.04 | no clear difference | True |
| 5 | Q1: gain from the features | M1_logreg_grip - M1_logreg | -0.038 | -0.056 | -0.02 | M1_logreg beats M1_logreg_grip | False |
| 5 | Q1: gain from the features | M2_rf_grip - M2_rf | -0.013 | -0.037 | 0.011 | no clear difference | True |
| 5 | Q2: gripper ladder | M3_gbt_grip - M1_logreg_grip | 0.128 | 0.097 | 0.158 | M3_gbt_grip clearly beats M1_logreg_grip | True |
| 5 | Q2: gripper ladder | M3_gbt_grip - M2_rf_grip | 0.125 | 0.099 | 0.152 | M3_gbt_grip clearly beats M2_rf_grip | True |
| 5 | Q2: gripper ladder | M2_rf_grip - M1_logreg_grip | 0.003 | -0.027 | 0.033 | no clear difference | True |
| 5 | vs best rule | M1_logreg_grip - R1 | -0.072 | -0.107 | -0.032 | R1 beats M1_logreg_grip | False |
| 5 | vs best rule | M2_rf_grip - R1 | -0.069 | -0.109 | -0.03 | R1 beats M2_rf_grip | False |
| 5 | vs best rule | M3_gbt_grip - R1 | 0.056 | 0.013 | 0.095 | M3_gbt_grip clearly beats R1 | True |
| 6 | Q1: gain from the features | M1_logreg_grip - M1_logreg | 0.043 | 0.025 | 0.061 | M1_logreg_grip beats M1_logreg | True |
| 6 | Q1: gain from the features | M2_rf_grip - M2_rf | 0.122 | 0.1 | 0.145 | M2_rf_grip clearly beats M2_rf | True |
| 6 | Q2: gripper ladder | M3_gbt_grip - M1_logreg_grip | 0.077 | 0.044 | 0.113 | M3_gbt_grip clearly beats M1_logreg_grip | True |
| 6 | Q2: gripper ladder | M3_gbt_grip - M2_rf_grip | -0.063 | -0.086 | -0.038 | M2_rf_grip beats M3_gbt_grip | False |
| 6 | Q2: gripper ladder | M2_rf_grip - M1_logreg_grip | 0.14 | 0.106 | 0.176 | M2_rf_grip clearly beats M1_logreg_grip | True |
| 6 | vs best rule | M1_logreg_grip - R10 | 0.058 | 0.02 | 0.096 | M1_logreg_grip clearly beats R10 | True |
| 6 | vs best rule | M2_rf_grip - R10 | 0.198 | 0.165 | 0.233 | M2_rf_grip clearly beats R10 | True |
| 6 | vs best rule | M3_gbt_grip - R10 | 0.135 | 0.098 | 0.169 | M3_gbt_grip clearly beats R10 | True |
| 8 | Q1: gain from the features | M1_logreg_grip - M1_logreg | -0.003 | -0.019 | 0.014 | no clear difference | True |
| 8 | Q1: gain from the features | M2_rf_grip - M2_rf | -0.035 | -0.055 | -0.015 | M2_rf beats M2_rf_grip | False |
| 8 | Q2: gripper ladder | M3_gbt_grip - M1_logreg_grip | 0.039 | -0.001 | 0.079 | no clear difference | True |
| 8 | Q2: gripper ladder | M3_gbt_grip - M2_rf_grip | 0.028 | 0.006 | 0.05 | M3_gbt_grip beats M2_rf_grip | True |
| 8 | Q2: gripper ladder | M2_rf_grip - M1_logreg_grip | 0.011 | -0.024 | 0.048 | no clear difference | True |
| 8 | vs best rule | M1_logreg_grip - R10 | -0.023 | -0.06 | 0.015 | no clear difference | False |
| 8 | vs best rule | M2_rf_grip - R10 | -0.012 | -0.047 | 0.021 | no clear difference | True |
| 8 | vs best rule | M3_gbt_grip - R10 | 0.015 | -0.015 | 0.048 | no clear difference | True |

Caveat (E24): the gripper features were chosen on development data (E20 failed, E21 worked), so the development gains may be optimistic; the lockbox is the honest test.
