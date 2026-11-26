# Task 07: gradient-boosted trees (robomimic)

Same pipeline as task 02 (features, splits, 30 Optuna trials, thresholds and calibration from validation folds only). Operating point: 5% false alarms. Chosen balance: {'cheap': 'weights', 'full': 'none'}.

| tier | t | model | balance | dataset | n_test | n_failures | roc_auc | pr_auc | roc_auc_fold_mean | detection_fa05 | detection_ci_low | detection_ci_high | false_alarm_rate | fa_ci_low | fa_ci_high | false_alarms_per_hour | fa_per_hour_ci_low | fa_per_hour_ci_high | detection_fa10 | detection_fa20 | detection_bar | fa_per_hour_at_bar | precision_at_5pct_failures | precision_at_10pct_failures | precision_at_20pct_failures | brier | ece | chosen_balance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheap | 15 | M3_gbt_pnorm | weights | robomimic | 960 | 569 | 0.521 | 0.64 | 0.572 | 0.046 | 0.029 | 0.064 | 0.033 | 0.017 | 0.051 | 9.476 | 4.9 | 14.673 | 0.084 | 0.176 | 0.021 | 3.645 | 0.067 | 0.132 | 0.256 | 0.289 | 0.237 | True |
| cheap | 30 | M3_gbt_pnorm | weights | robomimic | 960 | 569 | 0.642 | 0.724 | 0.703 | 0.054 | 0.037 | 0.073 | 0.013 | 0.003 | 0.025 | 3.645 | 0.746 | 7.125 | 0.13 | 0.271 | 0.019 | 1.458 | 0.183 | 0.321 | 0.516 | 0.291 | 0.199 | True |
| cheap | 45 | M3_gbt_pnorm | none | robomimic | 960 | 569 | 0.754 | 0.813 | 0.827 | 0.265 | 0.229 | 0.302 | 0.036 | 0.02 | 0.056 | 10.205 | 5.786 | 15.91 | 0.397 | 0.606 | 0.148 | 2.187 | 0.281 | 0.452 | 0.649 | 0.228 | 0.078 | False |
| cheap | 45 | M3_gbt_pnorm | undersample | robomimic | 960 | 569 | 0.791 | 0.821 | 0.822 | 0.323 | 0.286 | 0.361 | 0.066 | 0.041 | 0.09 | 18.951 | 11.782 | 25.551 | 0.503 | 0.64 | 0.179 | 5.102 | 0.204 | 0.351 | 0.549 | 0.221 | 0.071 | False |
| cheap | 45 | M3_gbt_pnorm | weights | robomimic | 960 | 569 | 0.749 | 0.81 | 0.82 | 0.269 | 0.233 | 0.302 | 0.043 | 0.024 | 0.064 | 12.391 | 6.9 | 18.31 | 0.418 | 0.617 | 0.141 | 3.645 | 0.246 | 0.407 | 0.607 | 0.23 | 0.075 | True |
| cheap | 60 | M3_gbt_pnorm | weights | robomimic | 922 | 569 | 0.738 | 0.818 | 0.878 | 0.373 | 0.333 | 0.41 | 0.068 | 0.042 | 0.096 | 19.377 | 11.841 | 27.421 | 0.499 | 0.684 | 0.241 | 12.11 | 0.224 | 0.378 | 0.578 | 0.236 | 0.155 | True |
| full | 15 | M3_gbt_pnorm | none | robomimic | 960 | 569 | 0.459 | 0.581 | 0.587 | 0.035 | 0.02 | 0.051 | 0.02 | 0.008 | 0.035 | 5.831 | 2.215 | 10.102 | 0.079 | 0.178 | 0.009 | 0.729 | 0.083 | 0.16 | 0.3 | 0.283 | 0.257 | True |
| full | 30 | M3_gbt_pnorm | none | robomimic | 960 | 569 | 0.662 | 0.732 | 0.754 | 0.135 | 0.106 | 0.162 | 0.02 | 0.007 | 0.035 | 5.831 | 2.127 | 9.857 | 0.232 | 0.385 | 0.058 | 2.916 | 0.258 | 0.424 | 0.623 | 0.266 | 0.133 | True |
| full | 45 | M3_gbt_pnorm | none | robomimic | 960 | 569 | 0.713 | 0.771 | 0.823 | 0.146 | 0.118 | 0.176 | 0.056 | 0.036 | 0.082 | 16.036 | 10.179 | 23.312 | 0.283 | 0.536 | 0.083 | 5.831 | 0.12 | 0.224 | 0.393 | 0.242 | 0.119 | True |
| full | 45 | M3_gbt_pnorm | undersample | robomimic | 960 | 569 | 0.777 | 0.811 | 0.839 | 0.313 | 0.274 | 0.351 | 0.09 | 0.062 | 0.117 | 25.512 | 17.724 | 33.353 | 0.446 | 0.645 | 0.22 | 18.223 | 0.155 | 0.28 | 0.466 | 0.228 | 0.106 | False |
| full | 45 | M3_gbt_pnorm | weights | robomimic | 960 | 569 | 0.728 | 0.763 | 0.831 | 0.214 | 0.18 | 0.247 | 0.051 | 0.031 | 0.074 | 14.578 | 8.922 | 21.008 | 0.357 | 0.592 | 0.137 | 7.289 | 0.181 | 0.318 | 0.512 | 0.238 | 0.105 | False |
| full | 60 | M3_gbt_pnorm | none | robomimic | 922 | 569 | 0.751 | 0.82 | 0.878 | 0.329 | 0.291 | 0.368 | 0.062 | 0.037 | 0.087 | 17.762 | 10.687 | 24.892 | 0.49 | 0.64 | 0.216 | 4.844 | 0.217 | 0.369 | 0.569 | 0.237 | 0.152 | True |

## GBT minus M1_logreg (paired bootstrap, detection at fa05)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 15 | M3_gbt_pnorm - M1_logreg | -0.054 | -0.08 | -0.028 | M1_logreg beats M3_gbt_pnorm |
| cheap | 30 | M3_gbt_pnorm - M1_logreg | -0.107 | -0.14 | -0.074 | M1_logreg beats M3_gbt_pnorm |
| cheap | 45 | M3_gbt_pnorm - M1_logreg | -0.097 | -0.144 | -0.05 | M1_logreg beats M3_gbt_pnorm |
| cheap | 60 | M3_gbt_pnorm - M1_logreg | -0.095 | -0.139 | -0.047 | M1_logreg beats M3_gbt_pnorm |
| full | 15 | M3_gbt_pnorm - M1_logreg | -0.114 | -0.142 | -0.085 | M1_logreg beats M3_gbt_pnorm |
| full | 30 | M3_gbt_pnorm - M1_logreg | -0.07 | -0.11 | -0.031 | M1_logreg beats M3_gbt_pnorm |
| full | 45 | M3_gbt_pnorm - M1_logreg | -0.295 | -0.337 | -0.257 | M1_logreg beats M3_gbt_pnorm |
| full | 60 | M3_gbt_pnorm - M1_logreg | -0.232 | -0.281 | -0.18 | M1_logreg beats M3_gbt_pnorm |

## GBT minus M2_rf (paired bootstrap, detection at fa05)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 15 | M3_gbt_pnorm - M2_rf | -0.104 | -0.133 | -0.076 | M2_rf beats M3_gbt_pnorm |
| cheap | 30 | M3_gbt_pnorm - M2_rf | -0.185 | -0.219 | -0.151 | M2_rf beats M3_gbt_pnorm |
| cheap | 45 | M3_gbt_pnorm - M2_rf | -0.097 | -0.141 | -0.051 | M2_rf beats M3_gbt_pnorm |
| cheap | 60 | M3_gbt_pnorm - M2_rf | -0.167 | -0.209 | -0.123 | M2_rf beats M3_gbt_pnorm |
| full | 15 | M3_gbt_pnorm - M2_rf | -0.151 | -0.182 | -0.121 | M2_rf beats M3_gbt_pnorm |
| full | 30 | M3_gbt_pnorm - M2_rf | -0.12 | -0.157 | -0.081 | M2_rf beats M3_gbt_pnorm |
| full | 45 | M3_gbt_pnorm - M2_rf | -0.316 | -0.36 | -0.272 | M2_rf beats M3_gbt_pnorm |
| full | 60 | M3_gbt_pnorm - M2_rf | -0.334 | -0.38 | -0.29 | M2_rf beats M3_gbt_pnorm |

## GBT minus M3_gbt (paired bootstrap, detection at fa05)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 15 | M3_gbt_pnorm - M3_gbt | -0.069 | -0.094 | -0.042 | M3_gbt beats M3_gbt_pnorm |
| cheap | 30 | M3_gbt_pnorm - M3_gbt | -0.07 | -0.096 | -0.045 | M3_gbt beats M3_gbt_pnorm |
| cheap | 45 | M3_gbt_pnorm - M3_gbt | 0.0 | -0.04 | 0.043 | no clear difference |
| cheap | 60 | M3_gbt_pnorm - M3_gbt | -0.165 | -0.205 | -0.124 | M3_gbt beats M3_gbt_pnorm |
| full | 15 | M3_gbt_pnorm - M3_gbt | -0.044 | -0.069 | -0.021 | M3_gbt beats M3_gbt_pnorm |
| full | 30 | M3_gbt_pnorm - M3_gbt | -0.051 | -0.084 | -0.016 | M3_gbt beats M3_gbt_pnorm |
| full | 45 | M3_gbt_pnorm - M3_gbt | -0.23 | -0.268 | -0.193 | M3_gbt beats M3_gbt_pnorm |
| full | 60 | M3_gbt_pnorm - M3_gbt | -0.308 | -0.352 | -0.265 | M3_gbt beats M3_gbt_pnorm |

## Top features by mean |SHAP| (cheap, t = 45)

| feature | mean_abs_shap | mean_shap_on_failures |
|---|---|---|
| action6__last | 0.5806 | 0.3057 |
| eef_pos1__max | 0.5787 | 0.2594 |
| eef_pos2__max | 0.3728 | 0.214 |
| gripper_qpos0__last | 0.3625 | 0.1899 |
| action6__max | 0.3332 | 0.235 |
| action5__change | 0.2451 | 0.1068 |
| action2__max | 0.1949 | 0.1188 |
| action3__mean | 0.1938 | 0.0881 |
| action4__mean | 0.1937 | 0.0935 |
| action4__std | 0.1929 | 0.0901 |
| action0__last | 0.1767 | 0.0717 |
| action1__min | 0.1704 | 0.0577 |
| action4__max | 0.1667 | 0.0802 |
| action5__max | 0.1628 | 0.0877 |
| action4__last | 0.1582 | 0.0775 |

## Top features by mean |SHAP| (full, t = 45)

| feature | mean_abs_shap | mean_shap_on_failures |
|---|---|---|
| can_pos2__last | 0.3908 | 0.1689 |
| action6__last | 0.3012 | 0.1427 |
| can_pos2__mean | 0.2938 | 0.1567 |
| eef_pos1__max | 0.2642 | 0.1276 |
| action6__max | 0.2514 | 0.1143 |
| can_to_eef_dist__last | 0.2297 | 0.0804 |
| gripper_qpos0__change | 0.1936 | 0.0803 |
| action3__change | 0.1699 | 0.0395 |
| action5__change | 0.1648 | 0.0642 |
| joint_pos5__min | 0.1484 | 0.0316 |
| action5__max | 0.1449 | 0.0506 |
| action4__std | 0.1439 | 0.0436 |
| eef_pos2__max | 0.1363 | 0.0768 |
| gripper_qpos0__min | 0.1357 | 0.0037 |
| joint_pos5__max | 0.1169 | 0.0336 |
