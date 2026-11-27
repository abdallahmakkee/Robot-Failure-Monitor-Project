# Task 07: gradient-boosted trees (armnetbench)

Same pipeline as task 02 (features, splits, 30 Optuna trials, thresholds and calibration from validation folds only). Operating point: 10% false alarms. Chosen balance: {'cheap': 'weights'}.

| tier | t | model | balance | dataset | n_test | n_failures | roc_auc | pr_auc | roc_auc_fold_mean | detection_fa10 | detection_ci_low | detection_ci_high | false_alarm_rate | fa_ci_low | fa_ci_high | false_alarms_per_hour | fa_per_hour_ci_low | fa_per_hour_ci_high | detection_fa05 | detection_fa20 | detection_bar | fa_per_hour_at_bar | precision_at_5pct_failures | precision_at_10pct_failures | precision_at_20pct_failures | brier | ece | chosen_balance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt_pnorm | weights | armnetbench | 1346 | 985 | 0.657 | 0.823 | 0.662 | 0.23 | 0.204 | 0.257 | 0.08 | 0.053 | 0.109 | 22.895 | 15.04 | 31.065 | 0.149 | 0.409 | 0.081 | 0.0 | 0.131 | 0.242 | 0.418 | 0.188 | 0.04 | True |
| cheap | 4 | M3_gbt_pnorm | weights | armnetbench | 1346 | 985 | 0.687 | 0.854 | 0.691 | 0.205 | 0.18 | 0.231 | 0.075 | 0.049 | 0.103 | 21.316 | 13.874 | 29.457 | 0.114 | 0.364 | 0.057 | 2.368 | 0.126 | 0.234 | 0.407 | 0.187 | 0.013 | True |
| cheap | 5 | M3_gbt_pnorm | none | armnetbench | 1345 | 985 | 0.74 | 0.874 | 0.733 | 0.322 | 0.293 | 0.352 | 0.075 | 0.049 | 0.105 | 21.375 | 14.055 | 29.869 | 0.192 | 0.493 | 0.08 | 3.167 | 0.184 | 0.323 | 0.518 | 0.167 | 0.021 | False |
| cheap | 5 | M3_gbt_pnorm | undersample | armnetbench | 1345 | 985 | 0.705 | 0.847 | 0.703 | 0.345 | 0.315 | 0.377 | 0.108 | 0.077 | 0.141 | 30.875 | 21.98 | 40.147 | 0.248 | 0.491 | 0.151 | 17.417 | 0.144 | 0.261 | 0.443 | 0.177 | 0.048 | False |
| cheap | 5 | M3_gbt_pnorm | weights | armnetbench | 1345 | 985 | 0.687 | 0.848 | 0.693 | 0.363 | 0.332 | 0.392 | 0.131 | 0.097 | 0.165 | 37.208 | 27.555 | 47.012 | 0.263 | 0.512 | 0.142 | 13.458 | 0.128 | 0.236 | 0.41 | 0.177 | 0.029 | True |
| cheap | 6 | M3_gbt_pnorm | weights | armnetbench | 1336 | 985 | 0.768 | 0.89 | 0.761 | 0.393 | 0.365 | 0.424 | 0.1 | 0.068 | 0.133 | 28.419 | 19.464 | 37.891 | 0.199 | 0.552 | 0.094 | 1.624 | 0.172 | 0.304 | 0.496 | 0.159 | 0.039 | True |
| cheap | 8 | M3_gbt_pnorm | weights | armnetbench | 1278 | 979 | 0.743 | 0.864 | 0.779 | 0.273 | 0.246 | 0.301 | 0.087 | 0.056 | 0.121 | 24.783 | 15.887 | 34.519 | 0.141 | 0.568 | 0.075 | 11.438 | 0.142 | 0.258 | 0.439 | 0.155 | 0.059 | True |

## GBT minus M1_logreg (paired bootstrap, detection at fa10)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt_pnorm - M1_logreg | 0.072 | 0.041 | 0.102 | M3_gbt_pnorm clearly beats M1_logreg |
| cheap | 4 | M3_gbt_pnorm - M1_logreg | -0.08 | -0.111 | -0.05 | M1_logreg beats M3_gbt_pnorm |
| cheap | 5 | M3_gbt_pnorm - M1_logreg | -0.004 | -0.042 | 0.033 | no clear difference |
| cheap | 6 | M3_gbt_pnorm - M1_logreg | 0.051 | 0.019 | 0.084 | M3_gbt_pnorm clearly beats M1_logreg |
| cheap | 8 | M3_gbt_pnorm - M1_logreg | -0.065 | -0.103 | -0.028 | M1_logreg beats M3_gbt_pnorm |

## GBT minus M2_rf (paired bootstrap, detection at fa10)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt_pnorm - M2_rf | 0.133 | 0.102 | 0.162 | M3_gbt_pnorm clearly beats M2_rf |
| cheap | 4 | M3_gbt_pnorm - M2_rf | 0.003 | -0.023 | 0.03 | no clear difference |
| cheap | 5 | M3_gbt_pnorm - M2_rf | 0.017 | -0.017 | 0.054 | no clear difference |
| cheap | 6 | M3_gbt_pnorm - M2_rf | -0.01 | -0.041 | 0.02 | no clear difference |
| cheap | 8 | M3_gbt_pnorm - M2_rf | -0.108 | -0.137 | -0.079 | M2_rf beats M3_gbt_pnorm |

## GBT minus M3_gbt (paired bootstrap, detection at fa10)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 2 | M3_gbt_pnorm - M3_gbt | 0.057 | 0.026 | 0.088 | M3_gbt_pnorm clearly beats M3_gbt |
| cheap | 4 | M3_gbt_pnorm - M3_gbt | -0.034 | -0.065 | -0.004 | M3_gbt beats M3_gbt_pnorm |
| cheap | 5 | M3_gbt_pnorm - M3_gbt | -0.023 | -0.059 | 0.014 | no clear difference |
| cheap | 6 | M3_gbt_pnorm - M3_gbt | -0.053 | -0.082 | -0.023 | M3_gbt beats M3_gbt_pnorm |
| cheap | 8 | M3_gbt_pnorm - M3_gbt | -0.084 | -0.11 | -0.054 | M3_gbt beats M3_gbt_pnorm |

## Top features by mean |SHAP| (cheap, t = 5)

| feature | mean_abs_shap | mean_shap_on_failures |
|---|---|---|
| track_err5__last | 0.4227 | 0.0971 |
| track_err5__mean | 0.3393 | 0.15 |
| joint_cmd5__last | 0.2116 | 0.041 |
| joint_cmd1__last | 0.2083 | 0.0446 |
| track_err2__last | 0.1928 | 0.0206 |
| joint_cmd2__std | 0.1868 | 0.0263 |
| track_err0__std | 0.178 | 0.0236 |
| track_err0__last | 0.1705 | 0.0318 |
| track_err5__std | 0.1672 | 0.0121 |
| track_err2__min | 0.1632 | 0.031 |
| track_err1__mean | 0.1402 | 0.0319 |
| joint_pos2__std | 0.1368 | 0.0247 |
| track_err3__change | 0.1334 | 0.0159 |
| track_err5__max | 0.1318 | 0.023 |
| joint_cmd5__max | 0.1257 | 0.0194 |
