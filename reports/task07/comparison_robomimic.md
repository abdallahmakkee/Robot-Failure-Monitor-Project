# Task 07: gradient-boosted trees (robomimic)

Same pipeline as task 02 (features, splits, 30 Optuna trials, thresholds and calibration from validation folds only). Operating point: 5% false alarms. Chosen balance: {'cheap': 'none', 'full': 'none'}.

| tier | t | model | balance | dataset | n_test | n_failures | roc_auc | pr_auc | roc_auc_fold_mean | detection_fa05 | detection_ci_low | detection_ci_high | false_alarm_rate | fa_ci_low | fa_ci_high | false_alarms_per_hour | fa_per_hour_ci_low | fa_per_hour_ci_high | detection_fa10 | detection_fa20 | detection_bar | fa_per_hour_at_bar | precision_at_5pct_failures | precision_at_10pct_failures | precision_at_20pct_failures | brier | ece | chosen_balance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheap | 15 | M3_gbt | none | robomimic | 960 | 569 | 0.539 | 0.606 | 0.579 | 0.114 | 0.086 | 0.141 | 0.041 | 0.023 | 0.06 | 11.662 | 6.509 | 17.134 | 0.146 | 0.228 | 0.044 | 2.916 | 0.128 | 0.237 | 0.411 | 0.275 | 0.161 | True |
| cheap | 30 | M3_gbt | none | robomimic | 960 | 569 | 0.711 | 0.724 | 0.742 | 0.125 | 0.098 | 0.151 | 0.026 | 0.01 | 0.042 | 7.289 | 2.915 | 11.875 | 0.246 | 0.469 | 0.065 | 2.916 | 0.204 | 0.352 | 0.549 | 0.205 | 0.091 | True |
| cheap | 45 | M3_gbt | none | robomimic | 960 | 569 | 0.855 | 0.889 | 0.831 | 0.269 | 0.233 | 0.306 | 0.043 | 0.025 | 0.065 | 12.391 | 7.026 | 18.389 | 0.543 | 0.768 | 0.162 | 6.56 | 0.246 | 0.407 | 0.607 | 0.159 | 0.035 | True |
| cheap | 45 | M3_gbt | undersample | robomimic | 960 | 569 | 0.867 | 0.882 | 0.829 | 0.371 | 0.332 | 0.411 | 0.069 | 0.043 | 0.094 | 19.68 | 12.257 | 26.834 | 0.617 | 0.821 | 0.223 | 6.56 | 0.22 | 0.374 | 0.573 | 0.149 | 0.034 | False |
| cheap | 45 | M3_gbt | weights | robomimic | 960 | 569 | 0.83 | 0.837 | 0.828 | 0.376 | 0.336 | 0.416 | 0.051 | 0.03 | 0.075 | 14.578 | 8.68 | 21.341 | 0.568 | 0.764 | 0.197 | 8.747 | 0.279 | 0.45 | 0.648 | 0.157 | 0.048 | False |
| cheap | 60 | M3_gbt | none | robomimic | 922 | 569 | 0.882 | 0.919 | 0.862 | 0.538 | 0.496 | 0.578 | 0.051 | 0.03 | 0.075 | 14.533 | 8.43 | 21.317 | 0.712 | 0.844 | 0.308 | 8.881 | 0.357 | 0.54 | 0.725 | 0.123 | 0.038 | True |
| full | 15 | M3_gbt | none | robomimic | 960 | 569 | 0.554 | 0.612 | 0.619 | 0.079 | 0.057 | 0.104 | 0.028 | 0.013 | 0.046 | 8.018 | 3.789 | 13.154 | 0.146 | 0.271 | 0.049 | 1.458 | 0.129 | 0.238 | 0.413 | 0.277 | 0.212 | True |
| full | 30 | M3_gbt | none | robomimic | 960 | 569 | 0.733 | 0.751 | 0.765 | 0.186 | 0.155 | 0.219 | 0.031 | 0.015 | 0.05 | 8.747 | 4.362 | 14.18 | 0.344 | 0.552 | 0.097 | 5.102 | 0.242 | 0.403 | 0.603 | 0.194 | 0.076 | True |
| full | 45 | M3_gbt | none | robomimic | 960 | 569 | 0.862 | 0.904 | 0.844 | 0.376 | 0.335 | 0.416 | 0.038 | 0.02 | 0.057 | 10.934 | 5.7 | 16.286 | 0.594 | 0.772 | 0.181 | 5.102 | 0.34 | 0.521 | 0.71 | 0.148 | 0.037 | True |
| full | 45 | M3_gbt | undersample | robomimic | 960 | 569 | 0.872 | 0.888 | 0.842 | 0.494 | 0.453 | 0.537 | 0.069 | 0.045 | 0.095 | 19.68 | 12.793 | 26.974 | 0.675 | 0.828 | 0.327 | 8.747 | 0.273 | 0.443 | 0.641 | 0.146 | 0.056 | False |
| full | 45 | M3_gbt | weights | robomimic | 960 | 569 | 0.87 | 0.905 | 0.837 | 0.432 | 0.39 | 0.474 | 0.051 | 0.031 | 0.073 | 14.578 | 8.746 | 20.769 | 0.596 | 0.796 | 0.246 | 6.56 | 0.308 | 0.484 | 0.679 | 0.15 | 0.044 | False |
| full | 60 | M3_gbt | none | robomimic | 922 | 569 | 0.899 | 0.941 | 0.892 | 0.636 | 0.594 | 0.674 | 0.04 | 0.02 | 0.063 | 11.303 | 5.814 | 17.918 | 0.759 | 0.865 | 0.459 | 4.037 | 0.458 | 0.641 | 0.8 | 0.114 | 0.036 | True |

## GBT minus M1_logreg (paired bootstrap, detection at fa05)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 15 | M3_gbt - M1_logreg | 0.014 | -0.016 | 0.043 | no clear difference |
| cheap | 30 | M3_gbt - M1_logreg | -0.037 | -0.068 | -0.007 | M1_logreg beats M3_gbt |
| cheap | 45 | M3_gbt - M1_logreg | -0.097 | -0.137 | -0.056 | M1_logreg beats M3_gbt |
| cheap | 60 | M3_gbt - M1_logreg | 0.07 | 0.028 | 0.115 | M3_gbt clearly beats M1_logreg |
| full | 15 | M3_gbt - M1_logreg | -0.07 | -0.1 | -0.041 | M1_logreg beats M3_gbt |
| full | 30 | M3_gbt - M1_logreg | -0.019 | -0.056 | 0.016 | no clear difference |
| full | 45 | M3_gbt - M1_logreg | -0.065 | -0.103 | -0.026 | M1_logreg beats M3_gbt |
| full | 60 | M3_gbt - M1_logreg | 0.076 | 0.04 | 0.113 | M3_gbt clearly beats M1_logreg |

## GBT minus M2_rf (paired bootstrap, detection at fa05)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 15 | M3_gbt - M2_rf | -0.035 | -0.061 | -0.007 | M2_rf beats M3_gbt |
| cheap | 30 | M3_gbt - M2_rf | -0.114 | -0.144 | -0.085 | M2_rf beats M3_gbt |
| cheap | 45 | M3_gbt - M2_rf | -0.097 | -0.133 | -0.06 | M2_rf beats M3_gbt |
| cheap | 60 | M3_gbt - M2_rf | -0.002 | -0.036 | 0.032 | no clear difference |
| full | 15 | M3_gbt - M2_rf | -0.107 | -0.135 | -0.078 | M2_rf beats M3_gbt |
| full | 30 | M3_gbt - M2_rf | -0.069 | -0.103 | -0.036 | M2_rf beats M3_gbt |
| full | 45 | M3_gbt - M2_rf | -0.086 | -0.128 | -0.045 | M2_rf beats M3_gbt |
| full | 60 | M3_gbt - M2_rf | -0.026 | -0.056 | 0.002 | no clear difference |

## Top features by mean |SHAP| (cheap, t = 45)

| feature | mean_abs_shap | mean_shap_on_failures |
|---|---|---|
| action6__last | 0.5293 | 0.2837 |
| eef_pos1__change | 0.5258 | 0.3318 |
| eef_pos2__last | 0.4704 | 0.3216 |
| action6__min | 0.4237 | 0.1904 |
| gripper_qpos0__max | 0.3013 | 0.0885 |
| action1__min | 0.2915 | 0.0964 |
| eef_pos2__mean | 0.2414 | 0.084 |
| action3__std | 0.2256 | 0.0432 |
| action6__max | 0.223 | 0.124 |
| action5__mean | 0.2106 | 0.123 |
| action3__mean | 0.1928 | 0.0332 |
| gripper_qpos0__change | 0.1921 | 0.0904 |
| eef_pos1__max | 0.1845 | 0.109 |
| action4__last | 0.1734 | 0.0736 |
| action5__last | 0.1718 | 0.0608 |

## Top features by mean |SHAP| (full, t = 45)

| feature | mean_abs_shap | mean_shap_on_failures |
|---|---|---|
| can_pos2__last | 0.4299 | 0.2715 |
| can_pos2__change | 0.3472 | 0.2191 |
| can_to_eef_dist__last | 0.2734 | 0.1368 |
| can_pos2__mean | 0.2213 | 0.16 |
| can_pos2__max | 0.2191 | 0.1499 |
| action6__last | 0.1708 | 0.081 |
| action6__min | 0.1322 | 0.0563 |
| can_to_eef0__last | 0.1252 | 0.0518 |
| action1__min | 0.0979 | 0.0334 |
| gripper_qpos0__max | 0.0809 | 0.0251 |
| action4__last | 0.0775 | 0.0341 |
| can_to_eef_dist__change | 0.0761 | 0.0271 |
| eef_pos1__change | 0.0728 | 0.05 |
| can_pos2__std | 0.0701 | 0.046 |
| gripper_qpos0__last | 0.0659 | 0.0315 |
