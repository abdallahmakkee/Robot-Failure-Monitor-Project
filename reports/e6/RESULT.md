# E6: shortcut controls (development data only)

Feature sets: all; no actions (commands removed); progress only (last and change of position channels).
Fingerprint: multinomial logistic regression predicts the policy, 5-fold stratified, 3 seeds, balanced accuracy. Ablation: logistic regression (C = 1, balanced weights, nothing tuned), leave-one-policy-out, threshold from inner folds. Cut-offs from the dated plan note (Nov 27).

## Headline

| Dataset | Sensors | Time | Features | Fingerprint (95% CI) | Chance | Fingerprint verdict | Detection (95% CI) | False alarms |
|---|---|---|---|---|---|---|---|---|
| Simulator (Can) | cheap | 2.25 s | all | 0.64 (0.62-0.68) | 0.25 | well above chance | 21.3% (17.9-24.6) | 3.8% |
| Simulator (Can) | cheap | 2.25 s | no actions | 0.54 (0.51-0.58) | 0.25 | well above chance | 27.9% (24.4-31.6) | 4.1% |
| Simulator (Can) | cheap | 2.25 s | progress only | 0.36 (0.34-0.40) | 0.25 | in between | 24.3% (21.1-27.9) | 5.1% |
| Simulator (Can) | full | 2.25 s | all | 0.66 (0.62-0.68) | 0.25 | well above chance | 28.8% (25.1-32.3) | 3.1% |
| Simulator (Can) | full | 2.25 s | no actions | 0.58 (0.55-0.62) | 0.25 | well above chance | 39.0% (35.0-43.1) | 4.6% |
| Simulator (Can) | full | 2.25 s | progress only | 0.40 (0.38-0.44) | 0.25 | in between | 48.9% (44.8-53.1) | 4.1% |
| Real arm | cheap | 5 s | all | 0.80 (0.78-0.82) | 0.20 | well above chance | 37.1% (33.9-39.9) | 9.7% |
| Real arm | cheap | 5 s | no actions | 0.56 (0.53-0.58) | 0.20 | well above chance | 23.7% (21.1-26.3) | 7.2% |
| Real arm | cheap | 5 s | progress only | 0.30 (0.27-0.32) | 0.20 | in between | 4.6% (3.2-5.8) | 9.4% |

## Differences in detection (paired bootstrap, percentage points)

| Dataset | Sensors | Model | Comparison | Difference (95% CI) | Reading |
|---|---|---|---|---|---|
| Simulator (Can) | cheap | logreg | all - no actions | -6.7 (-10.2 to -3.0) | small drop without actions (detection rises without them) |
| Simulator (Can) | cheap | logreg | all - progress only | -3.0 (-7.4 to +1.2) | progress only matches all |
| Simulator (Can) | full | logreg | all - no actions | -10.2 (-13.9 to -6.7) | small drop without actions (detection rises without them) |
| Simulator (Can) | full | logreg | all - progress only | -20.0 (-24.4 to -16.2) | progress only matches all (and beats it) |
| Real arm | cheap | logreg | all - no actions | +13.4 (+9.9 to +16.8) | large drop without actions |
| Real arm | cheap | logreg | all - progress only | +32.5 (+29.3 to +35.4) | progress only falls short |

## Against the plan's outcomes (logistic regression, headline times)

- Simulator (Can), cheap: mixed (fingerprint well above chance, small drop without actions (detection rises without them)): neither pre-written outcome holds; reported as is.
- Simulator (Can), full: mixed (fingerprint well above chance, small drop without actions (detection rises without them)): neither pre-written outcome holds; reported as is.
- Real arm, cheap: the monitor partly recognises policies: leave-one-policy-out results are the honest ones, and the drop goes in the limitations.

Fingerprinting is measured inside the development policies (a random split by design: the question is whether a policy can be recognised at all). Detection is always on an unseen policy.

## Every prediction time (logistic regression)

| dataset | tier | t | features | n_features | bal_acc | chance | detection | false_alarm_rate |
|---|---|---|---|---|---|---|---|---|
| robomimic | cheap | 15 | all | 156 | 0.709 | 0.25 | 0.074 | 0.033 |
| robomimic | cheap | 15 | no actions | 114 | 0.594 | 0.25 | 0.093 | 0.033 |
| robomimic | cheap | 15 | progress only | 10 | 0.378 | 0.25 | 0.062 | 0.056 |
| robomimic | cheap | 30 | all | 156 | 0.686 | 0.25 | 0.146 | 0.031 |
| robomimic | cheap | 30 | no actions | 114 | 0.569 | 0.25 | 0.195 | 0.038 |
| robomimic | cheap | 30 | progress only | 10 | 0.312 | 0.25 | 0.09 | 0.018 |
| robomimic | cheap | 45 | all | 156 | 0.641 | 0.25 | 0.213 | 0.038 |
| robomimic | cheap | 45 | no actions | 114 | 0.536 | 0.25 | 0.279 | 0.041 |
| robomimic | cheap | 45 | progress only | 10 | 0.36 | 0.25 | 0.243 | 0.051 |
| robomimic | cheap | 60 | all | 156 | 0.631 | 0.25 | 0.325 | 0.037 |
| robomimic | cheap | 60 | no actions | 114 | 0.518 | 0.25 | 0.355 | 0.045 |
| robomimic | cheap | 60 | progress only | 10 | 0.389 | 0.25 | 0.348 | 0.057 |
| robomimic | full | 15 | all | 198 | 0.735 | 0.25 | 0.083 | 0.031 |
| robomimic | full | 15 | no actions | 156 | 0.651 | 0.25 | 0.114 | 0.036 |
| robomimic | full | 15 | progress only | 24 | 0.444 | 0.25 | 0.141 | 0.064 |
| robomimic | full | 30 | all | 198 | 0.703 | 0.25 | 0.202 | 0.036 |
| robomimic | full | 30 | no actions | 156 | 0.618 | 0.25 | 0.257 | 0.051 |
| robomimic | full | 30 | progress only | 24 | 0.425 | 0.25 | 0.293 | 0.051 |
| robomimic | full | 45 | all | 198 | 0.656 | 0.25 | 0.288 | 0.031 |
| robomimic | full | 45 | no actions | 156 | 0.582 | 0.25 | 0.39 | 0.046 |
| robomimic | full | 45 | progress only | 24 | 0.402 | 0.25 | 0.489 | 0.041 |
| robomimic | full | 60 | all | 198 | 0.631 | 0.25 | 0.42 | 0.037 |
| robomimic | full | 60 | no actions | 156 | 0.545 | 0.25 | 0.482 | 0.048 |
| robomimic | full | 60 | progress only | 24 | 0.372 | 0.25 | 0.538 | 0.057 |
| armnetbench | cheap | 2 | all | 108 | 0.853 | 0.2 | 0.165 | 0.108 |
| armnetbench | cheap | 2 | no actions | 36 | 0.589 | 0.2 | 0.152 | 0.094 |
| armnetbench | cheap | 2 | progress only | 12 | 0.379 | 0.2 | 0.099 | 0.05 |
| armnetbench | cheap | 4 | all | 108 | 0.808 | 0.2 | 0.292 | 0.042 |
| armnetbench | cheap | 4 | no actions | 36 | 0.555 | 0.2 | 0.237 | 0.055 |
| armnetbench | cheap | 4 | progress only | 12 | 0.308 | 0.2 | 0.123 | 0.047 |
| armnetbench | cheap | 5 | all | 108 | 0.802 | 0.2 | 0.371 | 0.097 |
| armnetbench | cheap | 5 | no actions | 36 | 0.563 | 0.2 | 0.237 | 0.072 |
| armnetbench | cheap | 5 | progress only | 12 | 0.302 | 0.2 | 0.046 | 0.094 |
| armnetbench | cheap | 6 | all | 108 | 0.792 | 0.2 | 0.34 | 0.046 |
| armnetbench | cheap | 6 | no actions | 36 | 0.547 | 0.2 | 0.252 | 0.131 |
| armnetbench | cheap | 6 | progress only | 12 | 0.252 | 0.2 | 0.059 | 0.051 |
| armnetbench | cheap | 8 | all | 108 | 0.779 | 0.2 | 0.334 | 0.05 |
| armnetbench | cheap | 8 | no actions | 36 | 0.539 | 0.2 | 0.207 | 0.107 |
| armnetbench | cheap | 8 | progress only | 12 | 0.298 | 0.2 | 0.129 | 0.097 |

Plot: `e6_shortcut_controls.png`. Lockbox not read. Random forest not run (use --with-rf).
