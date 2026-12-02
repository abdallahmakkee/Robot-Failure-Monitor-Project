# E15: error analysis by failure type (simulator, development data only)

**Primary analysis: the watched sample.** The plan's gate (task 06): automatic failure types may be used for per-type results only if the blind replay check agrees on at least 27 of 30. It agreed on 22 of 30, so per-type results below use only the 30 watched attempts and their watched labels (`reports/task06/label_check_results.csv`). The analysis on all 569 development failures with the automatic labels is kept, unchanged, as an exploratory analysis: `RESULT_exploratory_automatic_labels.md`.

Nothing is retrained or re-thresholded: saved development predictions, frozen 5%-false-alarm thresholds from validation folds. Every watched attempt is a development attempt (checked against the splits file); the lockbox is not read.

## The watched sample

Drawn 10 per **automatic** type, not at random, so its type proportions and unweighted rates describe these 30 attempts only. 8 of the 30 watched labels are marked 'not sure'.

Automatic (rows) against watched (columns):

| failure_type_estimate | never lifted | lifted then dropped | lifted, not placed |
|---|---|---|---|
| never lifted | 10 | 0 | 0 |
| lifted then dropped | 2 | 4 | 4 |
| lifted, not placed | 2 | 0 | 8 |

## Detection by watched type, random forest at 2.25 s (5% false-alarm threshold)

| watched type | watched attempts | RF cheap: caught (95% Wilson) | RF full: caught (95% Wilson) | RF full, weighted to all dev failures (95%) |
|---|---|---|---|---|
| never lifted | 14 | 4/14 = 29% (12%-55%) | 4/14 = 29% (12%-55%) | 23% (1%-50%) |
| lifted then dropped | 4 | 1/4 = 25% (5%-70%) | 1/4 = 25% (5%-70%) | 25% (0%-75%) |
| lifted, not placed | 12 | 3/12 = 25% (9%-53%) | 1/12 = 8% (1%-35%) | 3% (0%-11%) |

The weighted column weights each watched attempt by (development failures of its automatic type) / 10, a stratified estimate for all development failures; with 10 attempts per stratum and only 4 watched drops its interval is wide and it is not a substitute for a larger watched sample. Every model, tier and time: `watched_detection_by_type.csv`.

**How noisy 10 per type is.** In the one stratum where the labels fully agree (automatic 'never lifted', 10 of 10 confirmed), the random forest with full sensors caught 2 of the 10 watched attempts, against 63% of all 362 such development failures. Drawing 2 or fewer by chance has probability 0.007: the watched sample happened to contain hard never-lifted attempts (task 06 drew them uniformly at random within each automatic type). So per-type rates from this sample, weighted or not, are imprecise, and differences between types on it should not be read as real.

## Prediction written in advance: object state helps more for drops than for never-lifted

Same test as before (gain = full minus cheap detection, same model, same attempts; 'confirmed' if the 95% interval lies above 0, 'opposite' if below), on the watched labels, stratified bootstrap. 'Inconclusive' when the interval spans 0.

| model | t | seconds | n_dropped | n_never_lifted | gain_dropped | gain_never_lifted | difference | ci_low | ci_high | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| M1_logreg | 15 | 0.75 | 4 | 14 | 0.0 | 0.071 | -0.071 | -0.25 | 0.0 | inconclusive |
| M1_logreg | 30 | 1.5 | 4 | 14 | 0.0 | 0.071 | -0.071 | -0.333 | 0.143 | inconclusive |
| M1_logreg | 45 | 2.25 | 4 | 14 | -0.25 | -0.071 | -0.179 | -0.8 | 0.254 | inconclusive |
| M1_logreg | 60 | 3.0 | 4 | 14 | 0.0 | 0.071 | -0.071 | -0.232 | 0.0 | inconclusive |
| M2_rf | 15 | 0.75 | 4 | 14 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | inconclusive |
| M2_rf | 30 | 1.5 | 4 | 14 | 0.0 | 0.0 | 0.0 | -0.214 | 0.16 | inconclusive |
| M2_rf | 45 | 2.25 | 4 | 14 | 0.0 | 0.0 | 0.0 | -0.288 | 0.333 | inconclusive |
| M2_rf | 60 | 3.0 | 4 | 14 | 0.25 | 0.286 | -0.036 | -0.5 | 0.6 | inconclusive |
| M3_gbt | 15 | 0.75 | 4 | 14 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | inconclusive |
| M3_gbt | 30 | 1.5 | 4 | 14 | 0.25 | -0.143 | 0.393 | 0.0 | 0.968 | inconclusive |
| M3_gbt | 45 | 2.25 | 4 | 14 | 0.0 | 0.071 | -0.071 | -0.308 | 0.154 | inconclusive |
| M3_gbt | 60 | 3.0 | 4 | 14 | 0.25 | 0.286 | -0.036 | -0.44 | 0.588 | inconclusive |

**Headline (M2_rf, 2.25 s): inconclusive.** With 4 watched drops the test has very little power, so this neither confirms nor rejects the prediction.

## Before and after

|  | Before (automatic labels) | After (watched sample) |
|---|---|---|
| Labels | automatic (height rule), failed the gate | watched (blind replay check) |
| Attempts | 569 development failures (362 / 178 / 29 by automatic type) | 30 watched failures (14 / 4 / 12 by watched type) |
| RF full, 2.25 s: never lifted caught | 63% | 29% of watched |
| RF full, 2.25 s: lifted then dropped caught | 16% | 25% of watched (n = 4) |
| RF full, 2.25 s: lifted, not placed caught | 21% | 8% of watched |
| Prediction test (gain dropped - gain never lifted) | -16.3 pts (-23.5 to -8.3): opposite | +0.0 pts (-28.8 to +33.3), n = 4 drops / 14 never lifted: inconclusive |
| Status | exploratory (labels failed the gate) | primary (the plan's fallback); inconclusive |

## Case studies

The 10 case studies (`cases.csv`, `case_explanations.md`) are the most confident misses and false alarms on all development attempts. Their sensor explanations come from recorded states and stay valid. The 5 missed failures carry the automatic label 'lifted then dropped'; none of them is in the watched sample, so that label is unverified (the check confirmed 4 of 10 such labels as real drops).
