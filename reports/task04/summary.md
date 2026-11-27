# Task 04: one-class (M4) and sequence (M5) models, development data only

Detection at the primary false-alarm rate (Can 5%, real arm 10%) with thresholds from validation folds only. *Test* = the held-out checkpoint or policy inside the development data (lockbox untouched). The best rule is chosen per tier and time on validation detection. Differences are paired bootstraps on the same attempts (95% intervals).


## robomimic: models

| tier | t | model | attempts | val_detection | test_detection | test_false_alarms | test_detection_fa20 | roc_auc_fold_mean | best_rule |
|---|---|---|---|---|---|---|---|---|---|
| cheap | 15 | M4_oneclass | 960 | 0.15 | 0.12 | 0.06 | 0.33 | 0.60 | R1 |
| cheap | 15 | M5_sequence | 960 | 0.20 | 0.10 | 0.02 | 0.23 | 0.59 | R1 |
| cheap | 30 | M4_oneclass | 960 | 0.22 | 0.28 | 0.08 | 0.51 | 0.69 | R11 |
| cheap | 30 | M5_sequence | 960 | 0.29 | 0.18 | 0.06 | 0.39 | 0.69 | R11 |
| cheap | 45 | M4_oneclass | 960 | 0.32 | 0.24 | 0.04 | 0.60 | 0.79 | R11 |
| cheap | 45 | M5_sequence | 960 | 0.50 | 0.39 | 0.05 | 0.77 | 0.84 | R11 |
| cheap | 60 | M4_oneclass | 922 | 0.45 | 0.40 | 0.06 | 0.74 | 0.80 | R11 |
| cheap | 60 | M5_sequence | 922 | 0.64 | 0.54 | 0.08 | 0.82 | 0.84 | R11 |
| full | 15 | M4_oneclass | 960 | 0.16 | 0.09 | 0.06 | 0.33 | 0.64 | R1 |
| full | 15 | M5_sequence | 960 | 0.18 | 0.06 | 0.04 | 0.19 | 0.55 | R1 |
| full | 30 | M4_oneclass | 960 | 0.23 | 0.30 | 0.07 | 0.54 | 0.70 | R5 |
| full | 30 | M5_sequence | 960 | 0.30 | 0.14 | 0.02 | 0.38 | 0.73 | R5 |
| full | 45 | M4_oneclass | 960 | 0.38 | 0.30 | 0.03 | 0.64 | 0.81 | R5 |
| full | 45 | M5_sequence | 960 | 0.53 | 0.40 | 0.08 | 0.70 | 0.83 | R5 |
| full | 60 | M4_oneclass | 922 | 0.56 | 0.48 | 0.06 | 0.74 | 0.84 | R5 |
| full | 60 | M5_sequence | 922 | 0.67 | 0.62 | 0.05 | 0.84 | 0.87 | R5 |


## robomimic: paired differences in detection at fa05

| tier | t | comparison | difference | ci_low | ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 15 | M4_oneclass - R1 | 0.07 | 0.04 | 0.10 | M4_oneclass clearly beats R1 |
| cheap | 15 | M5_sequence - R1 | 0.05 | 0.01 | 0.08 | M5_sequence beats R1 |
| cheap | 15 | M5_sequence - M4_oneclass | -0.03 | -0.06 | 0.00 | no clear difference |
| cheap | 30 | M4_oneclass - R11 | 0.10 | 0.06 | 0.14 | M4_oneclass clearly beats R11 |
| cheap | 30 | M5_sequence - R11 | 0.01 | -0.04 | 0.05 | no clear difference |
| cheap | 30 | M5_sequence - M4_oneclass | -0.10 | -0.14 | -0.05 | M4_oneclass beats M5_sequence |
| cheap | 45 | M4_oneclass - R11 | -0.10 | -0.15 | -0.05 | R11 beats M4_oneclass |
| cheap | 45 | M5_sequence - R11 | 0.04 | -0.01 | 0.10 | no clear difference |
| cheap | 45 | M5_sequence - M4_oneclass | 0.15 | 0.10 | 0.19 | M5_sequence clearly beats M4_oneclass |
| cheap | 60 | M4_oneclass - R11 | -0.07 | -0.12 | -0.02 | R11 beats M4_oneclass |
| cheap | 60 | M5_sequence - R11 | 0.07 | 0.02 | 0.12 | M5_sequence clearly beats R11 |
| cheap | 60 | M5_sequence - M4_oneclass | 0.15 | 0.10 | 0.20 | M5_sequence clearly beats M4_oneclass |
| full | 15 | M4_oneclass - R1 | 0.04 | 0.01 | 0.06 | M4_oneclass beats R1 |
| full | 15 | M5_sequence - R1 | 0.01 | -0.01 | 0.03 | no clear difference |
| full | 15 | M5_sequence - M4_oneclass | -0.03 | -0.06 | -0.00 | M4_oneclass beats M5_sequence |
| full | 30 | M4_oneclass - R5 | 0.06 | 0.02 | 0.09 | M4_oneclass clearly beats R5 |
| full | 30 | M5_sequence - R5 | -0.10 | -0.14 | -0.06 | R5 beats M5_sequence |
| full | 30 | M5_sequence - M4_oneclass | -0.16 | -0.20 | -0.12 | M4_oneclass beats M5_sequence |
| full | 45 | M4_oneclass - R5 | -0.09 | -0.12 | -0.05 | R5 beats M4_oneclass |
| full | 45 | M5_sequence - R5 | 0.01 | -0.04 | 0.06 | no clear difference |
| full | 45 | M5_sequence - M4_oneclass | 0.10 | 0.05 | 0.15 | M5_sequence clearly beats M4_oneclass |
| full | 60 | M4_oneclass - R5 | -0.04 | -0.08 | 0.00 | no clear difference |
| full | 60 | M5_sequence - R5 | 0.10 | 0.06 | 0.15 | M5_sequence clearly beats R5 |
| full | 60 | M5_sequence - M4_oneclass | 0.14 | 0.10 | 0.18 | M5_sequence clearly beats M4_oneclass |

## armnetbench: models

| tier | t | model | attempts | val_detection | test_detection | test_false_alarms | test_detection_fa20 | roc_auc_fold_mean | best_rule |
|---|---|---|---|---|---|---|---|---|---|
| cheap | 2 | M4_oneclass | 1346 | 0.26 | 0.21 | 0.11 | 0.34 | 0.58 | R11 |
| cheap | 2 | M5_sequence | 1346 | 0.36 | 0.29 | 0.10 | 0.43 | 0.67 | R11 |
| cheap | 4 | M4_oneclass | 1346 | 0.32 | 0.28 | 0.10 | 0.38 | 0.64 | S1 |
| cheap | 4 | M5_sequence | 1346 | 0.38 | 0.21 | 0.07 | 0.39 | 0.66 | S1 |
| cheap | 5 | M4_oneclass | 1345 | 0.32 | 0.29 | 0.10 | 0.41 | 0.65 | R1 |
| cheap | 5 | M5_sequence | 1345 | 0.46 | 0.36 | 0.08 | 0.52 | 0.73 | R1 |
| cheap | 6 | M4_oneclass | 1336 | 0.31 | 0.24 | 0.09 | 0.40 | 0.68 | R10 |
| cheap | 6 | M5_sequence | 1336 | 0.52 | 0.49 | 0.10 | 0.65 | 0.79 | R10 |
| cheap | 8 | M4_oneclass | 1278 | 0.37 | 0.34 | 0.06 | 0.46 | 0.68 | R10 |
| cheap | 8 | M5_sequence | 1278 | 0.56 | 0.46 | 0.08 | 0.66 | 0.79 | R10 |


## armnetbench: paired differences in detection at fa10

| tier | t | comparison | difference | ci_low | ci_high | verdict |
|---|---|---|---|---|---|---|
| cheap | 2 | M4_oneclass - R11 | 0.04 | 0.01 | 0.07 | M4_oneclass beats R11 |
| cheap | 2 | M5_sequence - R11 | 0.12 | 0.08 | 0.15 | M5_sequence clearly beats R11 |
| cheap | 2 | M5_sequence - M4_oneclass | 0.07 | 0.05 | 0.10 | M5_sequence clearly beats M4_oneclass |
| cheap | 4 | M4_oneclass - S1 | 0.00 | -0.03 | 0.03 | no clear difference |
| cheap | 4 | M5_sequence - S1 | -0.07 | -0.10 | -0.04 | S1 beats M5_sequence |
| cheap | 4 | M5_sequence - M4_oneclass | -0.07 | -0.10 | -0.04 | M4_oneclass beats M5_sequence |
| cheap | 5 | M4_oneclass - R1 | -0.11 | -0.15 | -0.07 | R1 beats M4_oneclass |
| cheap | 5 | M5_sequence - R1 | -0.04 | -0.08 | 0.00 | no clear difference |
| cheap | 5 | M5_sequence - M4_oneclass | 0.07 | 0.04 | 0.11 | M5_sequence clearly beats M4_oneclass |
| cheap | 6 | M4_oneclass - R10 | -0.09 | -0.12 | -0.05 | R10 beats M4_oneclass |
| cheap | 6 | M5_sequence - R10 | 0.17 | 0.13 | 0.21 | M5_sequence clearly beats R10 |
| cheap | 6 | M5_sequence - M4_oneclass | 0.25 | 0.21 | 0.29 | M5_sequence clearly beats M4_oneclass |
| cheap | 8 | M4_oneclass - R10 | -0.02 | -0.06 | 0.02 | no clear difference |
| cheap | 8 | M5_sequence - R10 | 0.10 | 0.06 | 0.14 | M5_sequence clearly beats R10 |
| cheap | 8 | M5_sequence - M4_oneclass | 0.12 | 0.09 | 0.17 | M5_sequence clearly beats M4_oneclass |


## robomimic: M5 settings chosen (folds)

| arch | balance | folds |
|---|---|---|
| cnn | none | 9 |
| cnn | weights | 9 |
| gru | weights | 7 |
| gru | none | 4 |
| gru | undersample | 2 |
| cnn | undersample | 1 |


## robomimic: M4 method chosen (folds)

| method | folds |
|---|---|
| iforest | 16 |
| mahalanobis | 13 |
| knn | 3 |


## armnetbench: M5 settings chosen (folds)

| arch | balance | folds |
|---|---|---|
| gru | none | 17 |
| gru | weights | 5 |
| cnn | weights | 3 |


## armnetbench: M4 method chosen (folds)

| method | folds |
|---|---|
| knn | 18 |
| mahalanobis | 6 |
| iforest | 1 |
