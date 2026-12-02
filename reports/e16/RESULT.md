# E16: is the warning early enough? (development data, unseen-policy folds)

**Stop time: median 1.9 s (hold + joint-space return home), measured in the Task 08 run (PR 36): 81 stops, all from the timeout at step 131; a stop at step 45 was not measured**

**Label caveat (task 06, Nov 28):** the 'lifted then dropped' type and its drop moment come from task 01's can-height rule. In the blind check of 30 watched replays only 4 of 10 automatic 'lifted then dropped' attempts were real drops: 4 were cans lowered while still held (or set on the divider) and 2 were tiny or ungripped lifts (reports/task06/label_check.md). So the dropped-can numbers below mix real drops with other failures, and the drop moment can be wrong for those. Because the labels failed the plan's gate (22 of 30, needed 27), the dropped-can numbers are **exploratory**: they cannot be recomputed on the watched sample (it has no verified drop moment), so they are kept as they are and no conclusion about drops is drawn from them. The primary E15 per-type analysis uses the watched sample only (reports/e15/RESULT.md).

Alarm at the headline check only (Can 2.25 s, real arm 5 s), as the frozen monitors do. Lead time = failure moment - alarm. Only 'lifted then dropped' has a real failure moment on Can; the other types and the real arm use the attempt's end, an upper bound. Dated plan note, Nov 28.

## Headline: dropped cans (Can)

| Sensors | Monitor | Abort time | Drops caught | Saved, of caught (95% CI) | Caught early enough, of all drops (95% CI) |
|---|---|---|---|---|---|
| cheap | R11 (deployed rule) | 1.9 s | 34 of 178 | 62% (44%-76%) | 12% (7%-16%) |
| cheap | M5_sequence (best ML) | 1.9 s | 39 of 178 | 33% (18%-49%) | 7% (4%-11%) |
| full | M2_rf (deployed ML) | 1.9 s | 29 of 178 | 55% (38%-76%) | 9% (5%-14%) |
| full | R5 (best rule) | 1.9 s | 32 of 178 | 31% (16%-47%) | 6% (2%-10%) |

Pre-registered reading: under 50% saved means alarms come too late to save most failures, and that is the headline limitation.

## Every group (upper bounds marked)

| dataset | tier | model | failures | abort_s | n_failures | detection | n_caught | saved | of_all | upper_bound |
|---|---|---|---|---|---|---|---|---|---|---|
| robomimic | cheap | R11 | all failures | 1.9 | 569 | 0.348 | 198 | 0.934 | 0.325 | True |
| robomimic | cheap | R11 | lifted then dropped | 1.9 | 178 | 0.191 | 34 | 0.618 | 0.118 | False |
| robomimic | cheap | R11 | never lifted | 1.9 | 362 | 0.436 | 158 | 1.0 | 0.436 | True |
| robomimic | cheap | R11 | lifted, not placed | 1.9 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | cheap | M5_sequence | all failures | 1.9 | 569 | 0.392 | 223 | 0.883 | 0.346 | True |
| robomimic | cheap | M5_sequence | lifted then dropped | 1.9 | 178 | 0.219 | 39 | 0.333 | 0.073 | False |
| robomimic | cheap | M5_sequence | never lifted | 1.9 | 362 | 0.5 | 181 | 1.0 | 0.5 | True |
| robomimic | cheap | M5_sequence | lifted, not placed | 1.9 | 29 | 0.103 | 3 | 1.0 | 0.103 | True |
| robomimic | full | M2_rf | all failures | 1.9 | 569 | 0.462 | 263 | 0.951 | 0.439 | True |
| robomimic | full | M2_rf | lifted then dropped | 1.9 | 178 | 0.163 | 29 | 0.552 | 0.09 | False |
| robomimic | full | M2_rf | never lifted | 1.9 | 362 | 0.63 | 228 | 1.0 | 0.63 | True |
| robomimic | full | M2_rf | lifted, not placed | 1.9 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | R5 | all failures | 1.9 | 569 | 0.392 | 223 | 0.901 | 0.353 | True |
| robomimic | full | R5 | lifted then dropped | 1.9 | 178 | 0.18 | 32 | 0.312 | 0.056 | False |
| robomimic | full | R5 | never lifted | 1.9 | 362 | 0.511 | 185 | 1.0 | 0.511 | True |
| robomimic | full | R5 | lifted, not placed | 1.9 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| armnetbench | cheap | M3_gbt_grip | all failures | 1.9 | 985 | 0.458 | 451 | 0.998 | 0.457 | True |
| armnetbench | cheap | R1 | all failures | 1.9 | 985 | 0.402 | 396 | 0.997 | 0.401 | True |

## Lead times of caught failures (seconds)

| dataset | tier | model | ftype | count | min | 10% | 50% | 90% | max |
|---|---|---|---|---|---|---|---|---|---|
| armnetbench | cheap | M3_gbt_grip | real arm (attempt end) | 451.0 | 1.75 | 16.05 | 23.5 | 44.5 | 53.3 |
| armnetbench | cheap | R1 | real arm (attempt end) | 396.0 | 1.75 | 15.85 | 19.05 | 41.48 | 53.3 |
| robomimic | cheap | M5_sequence | lifted then dropped | 39.0 | -1.1 | -0.17 | 1.0 | 3.19 | 4.75 |
| robomimic | cheap | M5_sequence | lifted, not placed | 3.0 | 5.25 | 5.25 | 5.25 | 5.25 | 5.25 |
| robomimic | cheap | M5_sequence | never lifted | 181.0 | 5.25 | 5.25 | 5.25 | 5.25 | 5.25 |
| robomimic | cheap | R11 | lifted then dropped | 34.0 | -1.1 | 0.64 | 2.58 | 4.2 | 5.1 |
| robomimic | cheap | R11 | lifted, not placed | 6.0 | 5.25 | 5.25 | 5.25 | 5.25 | 5.25 |
| robomimic | cheap | R11 | never lifted | 158.0 | 5.25 | 5.25 | 5.25 | 5.25 | 5.25 |
| robomimic | full | M2_rf | lifted then dropped | 29.0 | -0.25 | -0.07 | 2.5 | 4.23 | 5.1 |
| robomimic | full | M2_rf | lifted, not placed | 6.0 | 5.25 | 5.25 | 5.25 | 5.25 | 5.25 |
| robomimic | full | M2_rf | never lifted | 228.0 | 5.25 | 5.25 | 5.25 | 5.25 | 5.25 |
| robomimic | full | R5 | lifted then dropped | 32.0 | -0.75 | -0.15 | 0.38 | 3.74 | 5.1 |
| robomimic | full | R5 | lifted, not placed | 6.0 | 5.25 | 5.25 | 5.25 | 5.25 | 5.25 |
| robomimic | full | R5 | never lifted | 185.0 | 5.25 | 5.25 | 5.25 | 5.25 | 5.25 |

Plot: `e16_lead_time.png`. Lockbox not read.
