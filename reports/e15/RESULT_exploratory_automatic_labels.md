# E15 (exploratory, automatic labels): error analysis by failure type (simulator, development data)

**EXPLORATORY. Not the primary E15 result.** The failure types here are task 01's automatic estimates from the can's height. The plan trusts them for per-type results only if the task 06 replay check (set up by Rasha, 30 clips watched blind by Christia) agrees on at least 27 of 30. It agreed on 22 of 30 (only 4 of 10 automatic 'lifted then dropped' were real drops; `reports/task06/label_check.md`), so by the plan's fallback the primary analysis uses the watched sample only (`scripts/e15_watched_sample.py`, `RESULT.md`). The numbers below use the unverified automatic labels on all 569 development failures and are kept only as exploratory context; per-type conclusions should not be drawn from them.

Operating point: 5% false alarms, thresholds from validation folds only. Development attempts at 2.25 s per type (full sensors): {'never lifted': 362, 'lifted then dropped': 178, 'lifted, not placed': 29}.

## Detection per failure type at 2.25 s

| tier | model | (false-alarm rate) | lifted then dropped | lifted, not placed | never lifted |
|---|---|---|---|---|---|
| cheap | M1_logreg | 0.059 | 0.23 | 0.207 | 0.445 |
| cheap | M2_rf | 0.074 | 0.169 | 0.241 | 0.472 |
| cheap | M3_gbt | 0.043 | 0.124 | 0.207 | 0.345 |
| cheap | best rule (R11) | 0.051 | 0.191 | 0.207 | 0.436 |
| full | M1_logreg | 0.061 | 0.236 | 0.31 | 0.552 |
| full | M2_rf | 0.072 | 0.163 | 0.207 | 0.63 |
| full | M3_gbt | 0.038 | 0.157 | 0.172 | 0.5 |
| full | best rule (R5) | 0.049 | 0.18 | 0.207 | 0.511 |

Every time, with 95% intervals: `reports/e15/detection_by_type.csv`.

## Prediction written in advance: object state helps more for 'lifted then dropped' than for 'never lifted'

Gain = detection with full sensors minus cheap sensors, same model, same attempts. 'Confirmed' = the 95% interval of (gain on dropped - gain on never lifted) lies above 0 (the plan's definition of 'beats').

| model | t | seconds | gain_dropped | gain_never_lifted | n_dropped | n_never_lifted | difference | ci_low | ci_high | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| M1_logreg | 15 | 0.75 | 0.045 | 0.052 | 178 | 362 | -0.008 | -0.053 | 0.04 | not confirmed |
| M1_logreg | 30 | 1.5 | -0.017 | 0.077 | 178 | 362 | -0.094 | -0.16 | -0.03 | opposite |
| M1_logreg | 45 | 2.25 | 0.006 | 0.108 | 178 | 362 | -0.102 | -0.156 | -0.048 | opposite |
| M1_logreg | 60 | 3.0 | 0.039 | 0.124 | 178 | 362 | -0.085 | -0.148 | -0.024 | opposite |
| M2_rf | 15 | 0.75 | 0.039 | 0.036 | 178 | 362 | 0.003 | -0.036 | 0.045 | not confirmed |
| M2_rf | 30 | 1.5 | -0.017 | 0.028 | 178 | 362 | -0.044 | -0.095 | 0.005 | not confirmed |
| M2_rf | 45 | 2.25 | -0.006 | 0.157 | 178 | 362 | -0.163 | -0.235 | -0.083 | opposite |
| M2_rf | 60 | 3.0 | 0.011 | 0.185 | 178 | 362 | -0.174 | -0.244 | -0.113 | opposite |
| M3_gbt | 15 | 0.75 | -0.034 | -0.041 | 178 | 362 | 0.008 | -0.031 | 0.049 | not confirmed |
| M3_gbt | 30 | 1.5 | 0.028 | 0.083 | 178 | 362 | -0.055 | -0.105 | 0.001 | not confirmed |
| M3_gbt | 45 | 2.25 | 0.034 | 0.155 | 178 | 362 | -0.121 | -0.194 | -0.05 | opposite |
| M3_gbt | 60 | 3.0 | 0.039 | 0.141 | 178 | 362 | -0.102 | -0.169 | -0.027 | opposite |

**Headline (M2_rf, 2.25 s): opposite.**

## Case studies (M2_rf, full sensors, 2.25 s)

The 5 most confident missed failures (lowest score) and the 5 most confident false alarms (highest score), with their calibrated risk at every prediction time.

| case | id | checkpoint | ftype | score | thr_fa05 | risk_at_0.75s | risk_at_1.50s | risk_at_2.25s | risk_at_3.00s |
|---|---|---|---|---|---|---|---|---|---|
| missed failure (lowest score) | demo_2760 | 9.0 | lifted then dropped | 0.023 | 0.797 | 0.613 | 0.531 | 0.019 | 0.086 |
| missed failure (lowest score) | demo_3020 | 10.0 | lifted then dropped | 0.032 | 0.776 | 0.544 | 0.04 | 0.025 | 0.145 |
| missed failure (lowest score) | demo_3265 | 10.0 | lifted then dropped | 0.047 | 0.776 | 0.58 | 0.432 | 0.039 | 0.084 |
| missed failure (lowest score) | demo_3059 | 10.0 | lifted then dropped | 0.053 | 0.776 | 0.58 | 0.471 | 0.046 | 0.261 |
| missed failure (lowest score) | demo_3867 | 12.0 | lifted then dropped | 0.055 | 0.791 | 0.538 | 0.076 | 0.044 | 0.109 |
| false alarm (highest score) | demo_2986 | 9.0 | success | 0.931 | 0.797 | 0.613 | 0.549 | 0.97 | 0.614 |
| false alarm (highest score) | demo_3858 | 12.0 | success | 0.93 | 0.791 | 0.784 | 0.922 | 0.986 | 0.98 |
| false alarm (highest score) | demo_2842 | 9.0 | success | 0.93 | 0.797 | 0.613 | 0.338 | 0.969 | 0.949 |
| false alarm (highest score) | demo_3717 | 12.0 | success | 0.918 | 0.791 | 0.657 | 0.876 | 0.982 | 0.991 |
| false alarm (highest score) | demo_3610 | 12.0 | success | 0.905 | 0.791 | 0.739 | 0.948 | 0.978 | 0.948 |

The sensors behind each case: `reports/e15/case_explanations.md`.
