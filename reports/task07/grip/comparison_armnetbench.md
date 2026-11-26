# Task 07: gradient-boosted trees (armnetbench)

Same pipeline as task 02 (features, splits, 30 Optuna trials, thresholds and calibration from validation folds only). Operating point: 10% false alarms. Chosen balance: {'cheap': 'undersample'}.

| tier | t | model | balance | dataset | n_test | n_failures | roc_auc | pr_auc | roc_auc_fold_mean | detection_fa10 | detection_ci_low | detection_ci_high | false_alarm_rate | fa_ci_low | fa_ci_high | false_alarms_per_hour | fa_per_hour_ci_low | fa_per_hour_ci_high | detection_fa05 | detection_fa20 | detection_bar | fa_per_hour_at_bar | precision_at_5pct_failures | precision_at_10pct_failures | precision_at_20pct_failures | brier | ece | chosen_balance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt_grip | undersample | armnetbench | 1346 | 985 | 0.62 | 0.782 | 0.636 | 0.195 | 0.17 | 0.222 | 0.102 | 0.073 | 0.135 | 29.211 | 20.831 | 38.561 | 0.109 | 0.358 | 0.044 | 15.789 | 0.091 | 0.174 | 0.322 | 0.21 | 0.081 | True |
| cheap | 4 | M3_gbt_grip | undersample | armnetbench | 1346 | 985 | 0.665 | 0.836 | 0.702 | 0.284 | 0.256 | 0.313 | 0.094 | 0.066 | 0.125 | 26.842 | 18.843 | 35.727 | 0.186 | 0.448 | 0.095 | 10.263 | 0.137 | 0.251 | 0.43 | 0.194 | 0.058 | True |
| cheap | 5 | M3_gbt_grip | none | armnetbench | 1345 | 985 | 0.733 | 0.868 | 0.735 | 0.339 | 0.309 | 0.369 | 0.122 | 0.088 | 0.157 | 34.833 | 25.053 | 44.869 | 0.187 | 0.524 | 0.075 | 7.917 | 0.127 | 0.236 | 0.41 | 0.173 | 0.053 | False |
| cheap | 5 | M3_gbt_grip | undersample | armnetbench | 1345 | 985 | 0.753 | 0.884 | 0.748 | 0.458 | 0.428 | 0.488 | 0.133 | 0.099 | 0.169 | 38.0 | 28.329 | 48.215 | 0.266 | 0.596 | 0.131 | 7.917 | 0.153 | 0.276 | 0.462 | 0.165 | 0.029 | True |
| cheap | 5 | M3_gbt_grip | weights | armnetbench | 1345 | 985 | 0.749 | 0.872 | 0.747 | 0.354 | 0.327 | 0.384 | 0.089 | 0.059 | 0.119 | 25.333 | 16.9 | 33.793 | 0.171 | 0.562 | 0.065 | 5.542 | 0.173 | 0.307 | 0.499 | 0.165 | 0.027 | False |
| cheap | 6 | M3_gbt_grip | undersample | armnetbench | 1336 | 985 | 0.761 | 0.895 | 0.764 | 0.462 | 0.432 | 0.494 | 0.148 | 0.111 | 0.186 | 42.222 | 31.755 | 52.944 | 0.317 | 0.625 | 0.165 | 7.308 | 0.141 | 0.257 | 0.438 | 0.162 | 0.027 | True |
| cheap | 8 | M3_gbt_grip | undersample | armnetbench | 1278 | 979 | 0.77 | 0.896 | 0.781 | 0.374 | 0.344 | 0.407 | 0.084 | 0.054 | 0.118 | 23.829 | 15.51 | 33.647 | 0.253 | 0.59 | 0.124 | 4.766 | 0.19 | 0.332 | 0.528 | 0.151 | 0.025 | True |

## GBT minus M1_logreg (paired bootstrap, detection at fa10)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt_grip - M1_logreg | 0.037 | 0.016 | 0.057 | M3_gbt_grip beats M1_logreg |
| cheap | 4 | M3_gbt_grip - M1_logreg | -0.001 | -0.034 | 0.03 | no clear difference |
| cheap | 5 | M3_gbt_grip - M1_logreg | 0.09 | 0.058 | 0.124 | M3_gbt_grip clearly beats M1_logreg |
| cheap | 6 | M3_gbt_grip - M1_logreg | 0.12 | 0.086 | 0.156 | M3_gbt_grip clearly beats M1_logreg |
| cheap | 8 | M3_gbt_grip - M1_logreg | 0.036 | -0.001 | 0.072 | no clear difference |

## GBT minus M2_rf (paired bootstrap, detection at fa10)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt_grip - M2_rf | 0.097 | 0.075 | 0.124 | M3_gbt_grip clearly beats M2_rf |
| cheap | 4 | M3_gbt_grip - M2_rf | 0.082 | 0.053 | 0.11 | M3_gbt_grip clearly beats M2_rf |
| cheap | 5 | M3_gbt_grip - M2_rf | 0.112 | 0.082 | 0.139 | M3_gbt_grip clearly beats M2_rf |
| cheap | 6 | M3_gbt_grip - M2_rf | 0.059 | 0.034 | 0.085 | M3_gbt_grip clearly beats M2_rf |
| cheap | 8 | M3_gbt_grip - M2_rf | -0.007 | -0.034 | 0.019 | no clear difference |

## GBT minus M3_gbt (paired bootstrap, detection at fa10)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt_grip - M3_gbt | 0.021 | 0.0 | 0.043 | no clear difference |
| cheap | 4 | M3_gbt_grip - M3_gbt | 0.046 | 0.018 | 0.073 | M3_gbt_grip beats M3_gbt |
| cheap | 5 | M3_gbt_grip - M3_gbt | 0.071 | 0.044 | 0.096 | M3_gbt_grip clearly beats M3_gbt |
| cheap | 6 | M3_gbt_grip - M3_gbt | 0.016 | -0.011 | 0.043 | no clear difference |
| cheap | 8 | M3_gbt_grip - M3_gbt | 0.017 | -0.005 | 0.042 | no clear difference |

## Top features by mean |SHAP| (cheap, t = 5)

| feature | mean_abs_shap | mean_shap_on_failures |
|---|---|---|
| track_err5__last | 0.1467 | 0.0606 |
| joint_cmd2__std | 0.0824 | 0.0351 |
| grip_err_last1s_mean | 0.0763 | 0.0327 |
| track_err5__mean | 0.0522 | 0.0383 |
| joint_pos2__std | 0.0453 | 0.0196 |
| joint_pos5__last | 0.0404 | 0.0219 |
| track_err5__change | 0.0365 | 0.0142 |
| joint_pos5__change | 0.0339 | 0.0111 |
| track_err1__mean | 0.0299 | 0.0079 |
| track_err2__change | 0.0253 | 0.0121 |
| joint_cmd2__mean | 0.0222 | 0.0092 |
| joint_pos2__mean | 0.0219 | 0.0084 |
| track_err1__change | 0.0212 | 0.0042 |
| joint_cmd1__change | 0.0205 | 0.0041 |
| grip_pos_speed_last1s | 0.0187 | 0.0086 |
