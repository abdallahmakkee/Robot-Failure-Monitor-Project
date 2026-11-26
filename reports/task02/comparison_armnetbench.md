# Task 02 comparison: armnetbench

Splits: team. Features: team. Optuna trials per model and fold: 30.
Operating point: 10% false alarms (thresholds from validation folds only). Headline time: 5.
Class balance chosen on validation folds: {'cheap/logreg': 'weights', 'cheap/rf': 'weights'}.

## Models

| tier | t | model | balance | dataset | n_test | n_failures | roc_auc | pr_auc | roc_auc_fold_mean | detection_fa10 | detection_ci_low | detection_ci_high | false_alarm_rate | fa_ci_low | fa_ci_high | false_alarms_per_hour | fa_per_hour_ci_low | fa_per_hour_ci_high | detection_fa05 | detection_fa20 | detection_bar | fa_per_hour_at_bar | precision_at_5pct_failures | precision_at_10pct_failures | precision_at_20pct_failures | brier | ece | chosen_balance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheap | 2 | M1_logreg | weights | armnetbench | 1346 | 985 | 0.572 | 0.772 | 0.573 | 0.158 | 0.135 | 0.181 | 0.1 | 0.07 | 0.131 | 28.421 | 20.081 | 37.463 | 0.124 | 0.231 | 0.096 | 21.316 | 0.077 | 0.15 | 0.284 | 0.206 | 0.085 | True |
| cheap | 2 | M2_rf | weights | armnetbench | 1346 | 985 | 0.615 | 0.814 | 0.622 | 0.097 | 0.079 | 0.118 | 0.086 | 0.06 | 0.115 | 24.474 | 17.084 | 32.917 | 0.05 | 0.26 | 0.019 | 1.579 | 0.056 | 0.112 | 0.221 | 0.213 | 0.083 | True |
| cheap | 4 | M1_logreg | weights | armnetbench | 1346 | 985 | 0.67 | 0.851 | 0.671 | 0.285 | 0.257 | 0.312 | 0.058 | 0.035 | 0.083 | 16.579 | 9.949 | 23.755 | 0.206 | 0.422 | 0.122 | 4.737 | 0.205 | 0.353 | 0.551 | 0.192 | 0.052 | True |
| cheap | 4 | M2_rf | weights | armnetbench | 1346 | 985 | 0.706 | 0.852 | 0.691 | 0.202 | 0.178 | 0.227 | 0.064 | 0.039 | 0.09 | 18.158 | 11.225 | 25.618 | 0.124 | 0.373 | 0.063 | 6.316 | 0.143 | 0.261 | 0.442 | 0.195 | 0.038 | True |
| cheap | 5 | M1_logreg | none | armnetbench | 1345 | 985 | 0.72 | 0.874 | 0.715 | 0.363 | 0.332 | 0.393 | 0.061 | 0.038 | 0.088 | 17.417 | 10.695 | 24.987 | 0.262 | 0.502 | 0.155 | 4.75 | 0.238 | 0.398 | 0.598 | 0.173 | 0.044 | False |
| cheap | 5 | M1_logreg | undersample | armnetbench | 1345 | 985 | 0.704 | 0.87 | 0.689 | 0.374 | 0.345 | 0.401 | 0.114 | 0.083 | 0.149 | 32.458 | 23.732 | 42.431 | 0.264 | 0.493 | 0.176 | 6.333 | 0.147 | 0.267 | 0.451 | 0.178 | 0.038 | False |
| cheap | 5 | M1_logreg | weights | armnetbench | 1345 | 985 | 0.73 | 0.881 | 0.714 | 0.368 | 0.338 | 0.399 | 0.089 | 0.059 | 0.119 | 25.333 | 16.859 | 33.993 | 0.268 | 0.499 | 0.157 | 3.958 | 0.179 | 0.315 | 0.508 | 0.173 | 0.056 | True |
| cheap | 5 | M2_rf | none | armnetbench | 1345 | 985 | 0.723 | 0.845 | 0.729 | 0.304 | 0.273 | 0.334 | 0.128 | 0.097 | 0.162 | 36.417 | 27.725 | 46.197 | 0.2 | 0.528 | 0.076 | 7.125 | 0.111 | 0.209 | 0.373 | 0.164 | 0.027 | False |
| cheap | 5 | M2_rf | undersample | armnetbench | 1345 | 985 | 0.744 | 0.863 | 0.736 | 0.341 | 0.31 | 0.37 | 0.139 | 0.104 | 0.175 | 39.583 | 29.776 | 49.86 | 0.19 | 0.534 | 0.103 | 11.083 | 0.114 | 0.214 | 0.38 | 0.168 | 0.03 | False |
| cheap | 5 | M2_rf | weights | armnetbench | 1345 | 985 | 0.745 | 0.872 | 0.736 | 0.346 | 0.315 | 0.376 | 0.117 | 0.084 | 0.149 | 33.25 | 23.816 | 42.44 | 0.236 | 0.548 | 0.077 | 5.542 | 0.135 | 0.248 | 0.426 | 0.167 | 0.037 | True |
| cheap | 6 | M1_logreg | weights | armnetbench | 1336 | 985 | 0.764 | 0.886 | 0.748 | 0.342 | 0.311 | 0.372 | 0.063 | 0.04 | 0.091 | 17.863 | 11.335 | 25.913 | 0.256 | 0.538 | 0.21 | 8.12 | 0.223 | 0.378 | 0.577 | 0.162 | 0.015 | True |
| cheap | 6 | M2_rf | weights | armnetbench | 1336 | 985 | 0.795 | 0.9 | 0.803 | 0.403 | 0.373 | 0.434 | 0.1 | 0.069 | 0.133 | 28.419 | 19.71 | 38.004 | 0.278 | 0.634 | 0.119 | 4.06 | 0.175 | 0.31 | 0.503 | 0.153 | 0.044 | True |
| cheap | 8 | M1_logreg | weights | armnetbench | 1278 | 979 | 0.756 | 0.893 | 0.751 | 0.338 | 0.309 | 0.37 | 0.06 | 0.035 | 0.089 | 17.157 | 9.888 | 25.266 | 0.212 | 0.524 | 0.148 | 6.672 | 0.228 | 0.384 | 0.584 | 0.154 | 0.024 | True |
| cheap | 8 | M2_rf | weights | armnetbench | 1278 | 979 | 0.776 | 0.89 | 0.783 | 0.381 | 0.351 | 0.41 | 0.097 | 0.064 | 0.132 | 27.642 | 18.353 | 37.658 | 0.205 | 0.619 | 0.117 | 17.157 | 0.171 | 0.304 | 0.495 | 0.151 | 0.047 | True |

## RF vs LR (paired bootstrap, chosen balance)

| tier | t | comparison | detection_difference | diff_ci_low | diff_ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 2 | M2_rf - M1_logreg | -0.061 | -0.086 | -0.036 | M1_logreg beats M2_rf |
| cheap | 4 | M2_rf - M1_logreg | -0.083 | -0.114 | -0.056 | M1_logreg beats M2_rf |
| cheap | 5 | M2_rf - M1_logreg | -0.021 | -0.052 | 0.013 | no clear difference |
| cheap | 6 | M2_rf - M1_logreg | 0.061 | 0.024 | 0.098 | M2_rf clearly beats M1_logreg |
| cheap | 8 | M2_rf - M1_logreg | 0.043 | 0.007 | 0.078 | M2_rf beats M1_logreg |

Reliability diagram: reports/task02/reliability_armnetbench.png
