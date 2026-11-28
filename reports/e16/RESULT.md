# E16: is the warning early enough? (development data, unseen-policy folds)

**PROVISIONAL: task 05's measured abort time is not in yet, so several abort times are shown. Rerun with `--abort-time <median stop time>` for the result.**

Alarm at the headline check only (Can 2.25 s, real arm 5 s), as the frozen monitors do. Lead time = failure moment - alarm. Only 'lifted then dropped' has a real failure moment on Can; the other types and the real arm use the attempt's end, an upper bound. Dated plan note, Nov 28.

## Headline: dropped cans (Can)

| Sensors | Monitor | Abort time | Drops caught | Saved, of caught (95% CI) | Caught early enough, of all drops (95% CI) |
|---|---|---|---|---|---|
| cheap | R11 (deployed rule) | 0.5 s | 34 of 178 | 91% (82%-100%) | 17% (12%-23%) |
| cheap | R11 (deployed rule) | 1.0 s | 34 of 178 | 79% (65%-91%) | 15% (10%-21%) |
| cheap | R11 (deployed rule) | 2.0 s | 34 of 178 | 56% (38%-74%) | 11% (7%-15%) |
| cheap | R11 (deployed rule) | 3.0 s | 34 of 178 | 35% (21%-50%) | 7% (3%-11%) |
| cheap | R11 (deployed rule) | 4.0 s | 34 of 178 | 15% (3%-26%) | 3% (1%-5%) |
| cheap | M5_sequence (best ML) | 0.5 s | 39 of 178 | 62% (46%-77%) | 13% (9%-19%) |
| cheap | M5_sequence (best ML) | 1.0 s | 39 of 178 | 51% (36%-67%) | 11% (7%-16%) |
| cheap | M5_sequence (best ML) | 2.0 s | 39 of 178 | 28% (15%-44%) | 6% (3%-10%) |
| cheap | M5_sequence (best ML) | 3.0 s | 39 of 178 | 13% (3%-23%) | 3% (1%-6%) |
| cheap | M5_sequence (best ML) | 4.0 s | 39 of 178 | 5% (0%-13%) | 1% (0%-3%) |
| full | M2_rf (deployed ML) | 0.5 s | 29 of 178 | 86% (72%-97%) | 14% (10%-19%) |
| full | M2_rf (deployed ML) | 1.0 s | 29 of 178 | 83% (69%-97%) | 13% (8%-19%) |
| full | M2_rf (deployed ML) | 2.0 s | 29 of 178 | 55% (38%-72%) | 9% (5%-13%) |
| full | M2_rf (deployed ML) | 3.0 s | 29 of 178 | 31% (14%-48%) | 5% (2%-8%) |
| full | M2_rf (deployed ML) | 4.0 s | 29 of 178 | 14% (3%-28%) | 2% (1%-4%) |
| full | R5 (best rule) | 0.5 s | 32 of 178 | 50% (34%-66%) | 9% (5%-13%) |
| full | R5 (best rule) | 1.0 s | 32 of 178 | 41% (25%-59%) | 7% (4%-11%) |
| full | R5 (best rule) | 2.0 s | 32 of 178 | 31% (16%-47%) | 6% (3%-9%) |
| full | R5 (best rule) | 3.0 s | 32 of 178 | 19% (6%-31%) | 3% (1%-6%) |
| full | R5 (best rule) | 4.0 s | 32 of 178 | 6% (0%-16%) | 1% (0%-3%) |

Pre-registered reading: under 50% saved means alarms come too late to save most failures, and that is the headline limitation.

## Every group (upper bounds marked)

| dataset | tier | model | failures | abort_s | n_failures | detection | n_caught | saved | of_all | upper_bound |
|---|---|---|---|---|---|---|---|---|---|---|
| robomimic | cheap | R11 | all failures | 0.5 | 569 | 0.348 | 198 | 0.985 | 0.343 | True |
| robomimic | cheap | R11 | all failures | 1.0 | 569 | 0.348 | 198 | 0.965 | 0.336 | True |
| robomimic | cheap | R11 | all failures | 2.0 | 569 | 0.348 | 198 | 0.924 | 0.322 | True |
| robomimic | cheap | R11 | all failures | 3.0 | 569 | 0.348 | 198 | 0.889 | 0.309 | True |
| robomimic | cheap | R11 | all failures | 4.0 | 569 | 0.348 | 198 | 0.854 | 0.297 | True |
| robomimic | cheap | R11 | lifted then dropped | 0.5 | 178 | 0.191 | 34 | 0.912 | 0.174 | False |
| robomimic | cheap | R11 | lifted then dropped | 1.0 | 178 | 0.191 | 34 | 0.794 | 0.152 | False |
| robomimic | cheap | R11 | lifted then dropped | 2.0 | 178 | 0.191 | 34 | 0.559 | 0.107 | False |
| robomimic | cheap | R11 | lifted then dropped | 3.0 | 178 | 0.191 | 34 | 0.353 | 0.067 | False |
| robomimic | cheap | R11 | lifted then dropped | 4.0 | 178 | 0.191 | 34 | 0.147 | 0.028 | False |
| robomimic | cheap | R11 | never lifted | 0.5 | 362 | 0.436 | 158 | 1.0 | 0.436 | True |
| robomimic | cheap | R11 | never lifted | 1.0 | 362 | 0.436 | 158 | 1.0 | 0.436 | True |
| robomimic | cheap | R11 | never lifted | 2.0 | 362 | 0.436 | 158 | 1.0 | 0.436 | True |
| robomimic | cheap | R11 | never lifted | 3.0 | 362 | 0.436 | 158 | 1.0 | 0.436 | True |
| robomimic | cheap | R11 | never lifted | 4.0 | 362 | 0.436 | 158 | 1.0 | 0.436 | True |
| robomimic | cheap | R11 | lifted, not placed | 0.5 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | cheap | R11 | lifted, not placed | 1.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | cheap | R11 | lifted, not placed | 2.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | cheap | R11 | lifted, not placed | 3.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | cheap | R11 | lifted, not placed | 4.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | cheap | M5_sequence | all failures | 0.5 | 569 | 0.392 | 223 | 0.933 | 0.366 | True |
| robomimic | cheap | M5_sequence | all failures | 1.0 | 569 | 0.392 | 223 | 0.915 | 0.359 | True |
| robomimic | cheap | M5_sequence | all failures | 2.0 | 569 | 0.392 | 223 | 0.874 | 0.343 | True |
| robomimic | cheap | M5_sequence | all failures | 3.0 | 569 | 0.392 | 223 | 0.848 | 0.332 | True |
| robomimic | cheap | M5_sequence | all failures | 4.0 | 569 | 0.392 | 223 | 0.834 | 0.327 | True |
| robomimic | cheap | M5_sequence | lifted then dropped | 0.5 | 178 | 0.219 | 39 | 0.615 | 0.135 | False |
| robomimic | cheap | M5_sequence | lifted then dropped | 1.0 | 178 | 0.219 | 39 | 0.513 | 0.112 | False |
| robomimic | cheap | M5_sequence | lifted then dropped | 2.0 | 178 | 0.219 | 39 | 0.282 | 0.062 | False |
| robomimic | cheap | M5_sequence | lifted then dropped | 3.0 | 178 | 0.219 | 39 | 0.128 | 0.028 | False |
| robomimic | cheap | M5_sequence | lifted then dropped | 4.0 | 178 | 0.219 | 39 | 0.051 | 0.011 | False |
| robomimic | cheap | M5_sequence | never lifted | 0.5 | 362 | 0.5 | 181 | 1.0 | 0.5 | True |
| robomimic | cheap | M5_sequence | never lifted | 1.0 | 362 | 0.5 | 181 | 1.0 | 0.5 | True |
| robomimic | cheap | M5_sequence | never lifted | 2.0 | 362 | 0.5 | 181 | 1.0 | 0.5 | True |
| robomimic | cheap | M5_sequence | never lifted | 3.0 | 362 | 0.5 | 181 | 1.0 | 0.5 | True |
| robomimic | cheap | M5_sequence | never lifted | 4.0 | 362 | 0.5 | 181 | 1.0 | 0.5 | True |
| robomimic | cheap | M5_sequence | lifted, not placed | 0.5 | 29 | 0.103 | 3 | 1.0 | 0.103 | True |
| robomimic | cheap | M5_sequence | lifted, not placed | 1.0 | 29 | 0.103 | 3 | 1.0 | 0.103 | True |
| robomimic | cheap | M5_sequence | lifted, not placed | 2.0 | 29 | 0.103 | 3 | 1.0 | 0.103 | True |
| robomimic | cheap | M5_sequence | lifted, not placed | 3.0 | 29 | 0.103 | 3 | 1.0 | 0.103 | True |
| robomimic | cheap | M5_sequence | lifted, not placed | 4.0 | 29 | 0.103 | 3 | 1.0 | 0.103 | True |
| robomimic | full | M2_rf | all failures | 0.5 | 569 | 0.462 | 263 | 0.985 | 0.455 | True |
| robomimic | full | M2_rf | all failures | 1.0 | 569 | 0.462 | 263 | 0.981 | 0.453 | True |
| robomimic | full | M2_rf | all failures | 2.0 | 569 | 0.462 | 263 | 0.951 | 0.439 | True |
| robomimic | full | M2_rf | all failures | 3.0 | 569 | 0.462 | 263 | 0.924 | 0.427 | True |
| robomimic | full | M2_rf | all failures | 4.0 | 569 | 0.462 | 263 | 0.905 | 0.418 | True |
| robomimic | full | M2_rf | lifted then dropped | 0.5 | 178 | 0.163 | 29 | 0.862 | 0.14 | False |
| robomimic | full | M2_rf | lifted then dropped | 1.0 | 178 | 0.163 | 29 | 0.828 | 0.135 | False |
| robomimic | full | M2_rf | lifted then dropped | 2.0 | 178 | 0.163 | 29 | 0.552 | 0.09 | False |
| robomimic | full | M2_rf | lifted then dropped | 3.0 | 178 | 0.163 | 29 | 0.31 | 0.051 | False |
| robomimic | full | M2_rf | lifted then dropped | 4.0 | 178 | 0.163 | 29 | 0.138 | 0.022 | False |
| robomimic | full | M2_rf | never lifted | 0.5 | 362 | 0.63 | 228 | 1.0 | 0.63 | True |
| robomimic | full | M2_rf | never lifted | 1.0 | 362 | 0.63 | 228 | 1.0 | 0.63 | True |
| robomimic | full | M2_rf | never lifted | 2.0 | 362 | 0.63 | 228 | 1.0 | 0.63 | True |
| robomimic | full | M2_rf | never lifted | 3.0 | 362 | 0.63 | 228 | 1.0 | 0.63 | True |
| robomimic | full | M2_rf | never lifted | 4.0 | 362 | 0.63 | 228 | 1.0 | 0.63 | True |
| robomimic | full | M2_rf | lifted, not placed | 0.5 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | M2_rf | lifted, not placed | 1.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | M2_rf | lifted, not placed | 2.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | M2_rf | lifted, not placed | 3.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | M2_rf | lifted, not placed | 4.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | R5 | all failures | 0.5 | 569 | 0.392 | 223 | 0.928 | 0.364 | True |
| robomimic | full | R5 | all failures | 1.0 | 569 | 0.392 | 223 | 0.915 | 0.359 | True |
| robomimic | full | R5 | all failures | 2.0 | 569 | 0.392 | 223 | 0.901 | 0.353 | True |
| robomimic | full | R5 | all failures | 3.0 | 569 | 0.392 | 223 | 0.883 | 0.346 | True |
| robomimic | full | R5 | all failures | 4.0 | 569 | 0.392 | 223 | 0.865 | 0.339 | True |
| robomimic | full | R5 | lifted then dropped | 0.5 | 178 | 0.18 | 32 | 0.5 | 0.09 | False |
| robomimic | full | R5 | lifted then dropped | 1.0 | 178 | 0.18 | 32 | 0.406 | 0.073 | False |
| robomimic | full | R5 | lifted then dropped | 2.0 | 178 | 0.18 | 32 | 0.312 | 0.056 | False |
| robomimic | full | R5 | lifted then dropped | 3.0 | 178 | 0.18 | 32 | 0.188 | 0.034 | False |
| robomimic | full | R5 | lifted then dropped | 4.0 | 178 | 0.18 | 32 | 0.062 | 0.011 | False |
| robomimic | full | R5 | never lifted | 0.5 | 362 | 0.511 | 185 | 1.0 | 0.511 | True |
| robomimic | full | R5 | never lifted | 1.0 | 362 | 0.511 | 185 | 1.0 | 0.511 | True |
| robomimic | full | R5 | never lifted | 2.0 | 362 | 0.511 | 185 | 1.0 | 0.511 | True |
| robomimic | full | R5 | never lifted | 3.0 | 362 | 0.511 | 185 | 1.0 | 0.511 | True |
| robomimic | full | R5 | never lifted | 4.0 | 362 | 0.511 | 185 | 1.0 | 0.511 | True |
| robomimic | full | R5 | lifted, not placed | 0.5 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | R5 | lifted, not placed | 1.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | R5 | lifted, not placed | 2.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | R5 | lifted, not placed | 3.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | R5 | lifted, not placed | 4.0 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| armnetbench | cheap | M3_gbt_grip | all failures | 0.5 | 985 | 0.458 | 451 | 1.0 | 0.458 | True |
| armnetbench | cheap | M3_gbt_grip | all failures | 1.0 | 985 | 0.458 | 451 | 1.0 | 0.458 | True |
| armnetbench | cheap | M3_gbt_grip | all failures | 2.0 | 985 | 0.458 | 451 | 0.998 | 0.457 | True |
| armnetbench | cheap | M3_gbt_grip | all failures | 3.0 | 985 | 0.458 | 451 | 0.996 | 0.456 | True |
| armnetbench | cheap | M3_gbt_grip | all failures | 4.0 | 985 | 0.458 | 451 | 0.993 | 0.455 | True |
| armnetbench | cheap | R1 | all failures | 0.5 | 985 | 0.402 | 396 | 1.0 | 0.402 | True |
| armnetbench | cheap | R1 | all failures | 1.0 | 985 | 0.402 | 396 | 1.0 | 0.402 | True |
| armnetbench | cheap | R1 | all failures | 2.0 | 985 | 0.402 | 396 | 0.997 | 0.401 | True |
| armnetbench | cheap | R1 | all failures | 3.0 | 985 | 0.402 | 396 | 0.995 | 0.4 | True |
| armnetbench | cheap | R1 | all failures | 4.0 | 985 | 0.402 | 396 | 0.995 | 0.4 | True |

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
