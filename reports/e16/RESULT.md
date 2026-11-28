# E16: is the warning early enough? (development data, unseen-policy folds)

**Stop time: 2.65 s median (hold 0.2 s + return home 2.5 s), measured by Abdallah in task 05 Step 3 with only 3 distinct stops; provisional until the real run on seeds 3000-3199**

Alarm at the headline check only (Can 2.25 s, real arm 5 s), as the frozen monitors do. Lead time = failure moment - alarm. Only 'lifted then dropped' has a real failure moment on Can; the other types and the real arm use the attempt's end, an upper bound. Dated plan note, Nov 28.

## Headline: dropped cans (Can)

| Sensors | Monitor | Abort time | Drops caught | Saved, of caught (95% CI) | Caught early enough, of all drops (95% CI) |
|---|---|---|---|---|---|
| cheap | R11 (deployed rule) | 2.65 s | 34 of 178 | 50% (32%-68%) | 10% (6%-14%) |
| cheap | M5_sequence (best ML) | 2.65 s | 39 of 178 | 18% (8%-31%) | 4% (2%-7%) |
| full | M2_rf (deployed ML) | 2.65 s | 29 of 178 | 48% (31%-66%) | 8% (4%-12%) |
| full | R5 (best rule) | 2.65 s | 32 of 178 | 28% (12%-44%) | 5% (2%-9%) |

Pre-registered reading: under 50% saved means alarms come too late to save most failures, and that is the headline limitation.

## Every group (upper bounds marked)

| dataset | tier | model | failures | abort_s | n_failures | detection | n_caught | saved | of_all | upper_bound |
|---|---|---|---|---|---|---|---|---|---|---|
| robomimic | cheap | R11 | all failures | 2.65 | 569 | 0.348 | 198 | 0.914 | 0.318 | True |
| robomimic | cheap | R11 | lifted then dropped | 2.65 | 178 | 0.191 | 34 | 0.5 | 0.096 | False |
| robomimic | cheap | R11 | never lifted | 2.65 | 362 | 0.436 | 158 | 1.0 | 0.436 | True |
| robomimic | cheap | R11 | lifted, not placed | 2.65 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | cheap | M5_sequence | all failures | 2.65 | 569 | 0.392 | 223 | 0.857 | 0.336 | True |
| robomimic | cheap | M5_sequence | lifted then dropped | 2.65 | 178 | 0.219 | 39 | 0.179 | 0.039 | False |
| robomimic | cheap | M5_sequence | never lifted | 2.65 | 362 | 0.5 | 181 | 1.0 | 0.5 | True |
| robomimic | cheap | M5_sequence | lifted, not placed | 2.65 | 29 | 0.103 | 3 | 1.0 | 0.103 | True |
| robomimic | full | M2_rf | all failures | 2.65 | 569 | 0.462 | 263 | 0.943 | 0.436 | True |
| robomimic | full | M2_rf | lifted then dropped | 2.65 | 178 | 0.163 | 29 | 0.483 | 0.079 | False |
| robomimic | full | M2_rf | never lifted | 2.65 | 362 | 0.63 | 228 | 1.0 | 0.63 | True |
| robomimic | full | M2_rf | lifted, not placed | 2.65 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| robomimic | full | R5 | all failures | 2.65 | 569 | 0.392 | 223 | 0.897 | 0.351 | True |
| robomimic | full | R5 | lifted then dropped | 2.65 | 178 | 0.18 | 32 | 0.281 | 0.051 | False |
| robomimic | full | R5 | never lifted | 2.65 | 362 | 0.511 | 185 | 1.0 | 0.511 | True |
| robomimic | full | R5 | lifted, not placed | 2.65 | 29 | 0.207 | 6 | 1.0 | 0.207 | True |
| armnetbench | cheap | M3_gbt_grip | all failures | 2.65 | 985 | 0.458 | 451 | 0.996 | 0.456 | True |
| armnetbench | cheap | R1 | all failures | 2.65 | 985 | 0.402 | 396 | 0.995 | 0.4 | True |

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
