# Task 07: gradient-boosted trees (armnetbench)

Same pipeline as task 02 (features, splits, 30 Optuna trials, thresholds and calibration from validation folds only). Operating point: 10% false alarms. Chosen balance: {'cheap': 'weights'}.

| tier | t | model | balance | dataset | n_test | n_failures | roc_auc | pr_auc | roc_auc_fold_mean | detection_fa10 | detection_ci_low | detection_ci_high | false_alarm_rate | fa_ci_low | fa_ci_high | false_alarms_per_hour | fa_per_hour_ci_low | fa_per_hour_ci_high | detection_fa05 | detection_fa20 | detection_bar | fa_per_hour_at_bar | precision_at_5pct_failures | precision_at_10pct_failures | precision_at_20pct_failures | brier | ece | chosen_balance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt | weights | armnetbench | 1346 | 985 | 0.639 | 0.805 | 0.658 | 0.174 | 0.151 | 0.196 | 0.094 | 0.066 | 0.127 | 26.842 | 18.739 | 36.179 | 0.123 | 0.277 | 0.094 | 15.789 | 0.088 | 0.17 | 0.315 | 0.207 | 0.07 | True |
| cheap | 4 | M3_gbt | weights | armnetbench | 1346 | 985 | 0.712 | 0.854 | 0.726 | 0.239 | 0.212 | 0.263 | 0.064 | 0.04 | 0.09 | 18.158 | 11.362 | 25.762 | 0.127 | 0.407 | 0.056 | 5.526 | 0.165 | 0.294 | 0.484 | 0.185 | 0.043 | True |
| cheap | 5 | M3_gbt | none | armnetbench | 1345 | 985 | 0.735 | 0.863 | 0.732 | 0.349 | 0.319 | 0.38 | 0.106 | 0.077 | 0.138 | 30.083 | 21.806 | 39.397 | 0.2 | 0.531 | 0.082 | 6.333 | 0.148 | 0.269 | 0.453 | 0.17 | 0.037 | False |
| cheap | 5 | M3_gbt | undersample | armnetbench | 1345 | 985 | 0.75 | 0.871 | 0.759 | 0.444 | 0.414 | 0.474 | 0.133 | 0.099 | 0.167 | 38.0 | 28.34 | 47.503 | 0.252 | 0.581 | 0.139 | 7.917 | 0.149 | 0.27 | 0.454 | 0.164 | 0.029 | False |
| cheap | 5 | M3_gbt | weights | armnetbench | 1345 | 985 | 0.766 | 0.888 | 0.751 | 0.387 | 0.357 | 0.418 | 0.103 | 0.073 | 0.133 | 29.292 | 20.815 | 37.832 | 0.273 | 0.535 | 0.115 | 8.708 | 0.165 | 0.295 | 0.485 | 0.163 | 0.031 | True |
| cheap | 6 | M3_gbt | weights | armnetbench | 1336 | 985 | 0.818 | 0.92 | 0.802 | 0.446 | 0.415 | 0.475 | 0.108 | 0.077 | 0.14 | 30.855 | 21.854 | 39.84 | 0.303 | 0.637 | 0.121 | 2.436 | 0.178 | 0.314 | 0.507 | 0.147 | 0.027 | True |
| cheap | 8 | M3_gbt | weights | armnetbench | 1278 | 979 | 0.744 | 0.868 | 0.776 | 0.356 | 0.328 | 0.387 | 0.084 | 0.054 | 0.119 | 23.829 | 15.351 | 33.805 | 0.184 | 0.615 | 0.08 | 9.532 | 0.183 | 0.321 | 0.516 | 0.146 | 0.022 | True |

## GBT minus M1_logreg (paired bootstrap, detection at fa10)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt - M1_logreg | 0.015 | -0.004 | 0.035 | no clear difference |
| cheap | 4 | M3_gbt - M1_logreg | -0.047 | -0.076 | -0.019 | M1_logreg beats M3_gbt |
| cheap | 5 | M3_gbt - M1_logreg | 0.019 | -0.011 | 0.05 | no clear difference |
| cheap | 6 | M3_gbt - M1_logreg | 0.104 | 0.068 | 0.138 | M3_gbt clearly beats M1_logreg |
| cheap | 8 | M3_gbt - M1_logreg | 0.018 | -0.016 | 0.051 | no clear difference |

## GBT minus M2_rf (paired bootstrap, detection at fa10)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt - M2_rf | 0.076 | 0.052 | 0.101 | M3_gbt clearly beats M2_rf |
| cheap | 4 | M3_gbt - M2_rf | 0.037 | 0.011 | 0.062 | M3_gbt beats M2_rf |
| cheap | 5 | M3_gbt - M2_rf | 0.041 | 0.014 | 0.066 | M3_gbt beats M2_rf |
| cheap | 6 | M3_gbt - M2_rf | 0.043 | 0.015 | 0.068 | M3_gbt beats M2_rf |
| cheap | 8 | M3_gbt - M2_rf | -0.025 | -0.046 | -0.001 | M2_rf beats M3_gbt |

## Top features by mean |SHAP| (cheap, t = 5)

| feature | mean_abs_shap | mean_shap_on_failures |
|---|---|---|
| track_err5__mean | 0.4622 | 0.2426 |
| track_err5__last | 0.2808 | 0.0858 |
| track_err5__change | 0.2341 | 0.0594 |
| track_err4__change | 0.2064 | 0.0508 |
| track_err5__max | 0.1948 | 0.0452 |
| joint_pos2__std | 0.1878 | 0.0643 |
| track_err1__max | 0.1409 | 0.0457 |
| track_err1__min | 0.14 | 0.0329 |
| track_err1__change | 0.1195 | 0.0254 |
| track_err1__mean | 0.116 | 0.0259 |
| joint_cmd3__mean | 0.108 | 0.0265 |
| track_err2__min | 0.1022 | 0.018 |
| joint_pos5__last | 0.0948 | 0.0254 |
| track_err2__last | 0.094 | 0.014 |
| track_err0__last | 0.0866 | 0.0168 |
