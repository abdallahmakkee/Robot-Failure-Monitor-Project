# Rules: summary (task 03, development data only)

Detection = share of failures with an alarm by the prediction time, at the primary false-alarm rate (Can 5%, real arm 10%), with thresholds from validation folds only. *Test* = the held-out checkpoint or policy inside the development data (the lockbox is untouched). The best rule is the one with the highest **validation** detection; its test-fold numbers are shown, not used to choose it.


## armnetbench: best rule per tier and time

| tier | t | rule | val_detection | test_detection | test_false_alarms | test_detection_fa20 | roc_auc |
|---|---|---|---|---|---|---|---|
| cheap | 2 | R11 | 0.25 | 0.17 | 0.15 | 0.28 | 0.51 |
| cheap | 4 | S1 | 0.27 | 0.28 | 0.09 | 0.42 | 0.66 |
| cheap | 5 | R1 | 0.39 | 0.40 | 0.10 | 0.52 | 0.62 |
| cheap | 6 | R10 | 0.34 | 0.33 | 0.13 | 0.57 | 0.69 |
| cheap | 8 | R10 | 0.35 | 0.36 | 0.11 | 0.51 | 0.64 |


### armnetbench: every rule, validation detection (main version)

| rule | cheap t=2 | cheap t=4 | cheap t=5 | cheap t=6 | cheap t=8 |
|---|---|---|---|---|---|
| R0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R1 | 0.14 | 0.16 | 0.39 | 0.30 | 0.26 |
| R10 | 0.19 | 0.19 | 0.25 | 0.34 | 0.35 |
| R11 | 0.25 | 0.25 | 0.24 | 0.24 | 0.30 |
| R2 | 0.09 | 0.07 | 0.09 | 0.14 | 0.20 |
| R3 | 0.10 | 0.14 | 0.21 | 0.18 | 0.29 |
| R4 | 0.11 | 0.10 | 0.11 | 0.12 | 0.13 |
| R8 | 0.13 | 0.14 | 0.15 | 0.21 | 0.33 |
| S1 | 0.20 | 0.27 | 0.27 | 0.30 | 0.32 |
| T1 | 0.11 | 0.17 | 0.19 | 0.22 | 0.18 |


## Real arm: best rule with the task (per-task thresholds), without it (one pooled threshold), and on an unseen task (E19, leave one task out)

| version | t | best_rule | val_detection | test_detection | test_false_alarms |
|---|---|---|---|---|---|
| main | 2 | R11 | 0.25 | 0.17 | 0.15 |
| main | 4 | S1 | 0.27 | 0.28 | 0.09 |
| main | 5 | R1 | 0.39 | 0.40 | 0.10 |
| main | 6 | R10 | 0.34 | 0.33 | 0.13 |
| main | 8 | R10 | 0.35 | 0.36 | 0.11 |
| notask | 2 | R11 | 0.28 | 0.28 | 0.14 |
| notask | 4 | S1 | 0.30 | 0.28 | 0.06 |
| notask | 5 | S1 | 0.33 | 0.32 | 0.07 |
| notask | 6 | S1 | 0.34 | 0.31 | 0.07 |
| notask | 8 | S1 | 0.35 | 0.33 | 0.07 |
| unseen_task | 2 | R11 | 0.28 | 0.26 | 0.12 |
| unseen_task | 4 | R11 | 0.27 | 0.28 | 0.11 |
| unseen_task | 5 | R1 | 0.29 | 0.29 | 0.22 |
| unseen_task | 6 | R10 | 0.28 | 0.24 | 0.21 |
| unseen_task | 8 | R10 | 0.27 | 0.27 | 0.27 |

## robomimic: best rule per tier and time

| tier | t | rule | val_detection | test_detection | test_false_alarms | test_detection_fa20 | roc_auc |
|---|---|---|---|---|---|---|---|
| cheap | 15 | R1 | 0.18 | 0.05 | 0.06 | 0.27 | 0.52 |
| cheap | 30 | R11 | 0.19 | 0.17 | 0.07 | 0.45 | 0.62 |
| cheap | 45 | R11 | 0.33 | 0.35 | 0.05 | 0.67 | 0.82 |
| cheap | 60 | R11 | 0.41 | 0.47 | 0.10 | 0.67 | 0.54 |
| full | 15 | R1 | 0.18 | 0.05 | 0.06 | 0.27 | 0.52 |
| full | 30 | R5 | 0.23 | 0.24 | 0.06 | 0.54 | 0.70 |
| full | 45 | R5 | 0.39 | 0.39 | 0.05 | 0.60 | 0.74 |
| full | 60 | R5 | 0.52 | 0.52 | 0.06 | 0.66 | 0.82 |


### robomimic: every rule, validation detection (main version)

| rule | cheap t=15 | cheap t=30 | cheap t=45 | cheap t=60 | full t=15 | full t=30 | full t=45 | full t=60 |
|---|---|---|---|---|---|---|---|---|
| R0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R1 | 0.18 | 0.14 | 0.17 | 0.39 | 0.18 | 0.14 | 0.17 | 0.39 |
| R11 | 0.15 | 0.19 | 0.33 | 0.41 | 0.15 | 0.19 | 0.33 | 0.41 |
| R2 | 0.14 | 0.15 | 0.16 | 0.31 | 0.14 | 0.15 | 0.16 | 0.31 |
| R3 | 0.04 | 0.11 | 0.19 | 0.31 | 0.04 | 0.11 | 0.19 | 0.31 |
| R4 | 0.06 | 0.12 | 0.10 | 0.12 | 0.06 | 0.12 | 0.10 | 0.12 |
| R5 | nan | nan | nan | nan | 0.16 | 0.23 | 0.39 | 0.52 |
| R6 | nan | nan | nan | nan | 0.06 | 0.14 | 0.24 | 0.44 |
| R7 | nan | nan | nan | nan | 0.00 | 0.21 | 0.29 | 0.33 |
| R8 | 0.10 | 0.15 | 0.25 | 0.38 | 0.10 | 0.15 | 0.25 | 0.38 |
| R9 | nan | nan | nan | nan | 0.11 | 0.14 | 0.37 | 0.51 |
| S1 | 0.13 | 0.19 | 0.22 | 0.26 | 0.09 | 0.19 | 0.24 | 0.31 |
| T1 | 0.08 | 0.14 | 0.29 | 0.28 | 0.09 | 0.11 | 0.22 | 0.42 |


## R9 escalation: share of attempts that request the object state

| t | tracking_share |
|---|---|
| 15.00 | 0.05 |
| 30.00 | 0.44 |
| 45.00 | 0.71 |
| 60.00 | 0.78 |
