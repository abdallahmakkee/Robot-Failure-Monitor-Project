# E22 and E23 (real arm, development data, from saved predictions)

## E22: majority vote (2 of LR, RF, GBT+gripper) vs GBT+gripper alone, 10% false-alarm thresholds

| t | n | vote_detection | vote_false_alarms | gbt_grip_detection | gbt_grip_false_alarms | detection_difference | diff_ci_low | diff_ci_high |
|---|---|---|---|---|---|---|---|---|
| 2 | 1346 | 0.15 | 0.089 | 0.195 | 0.102 | -0.045 | -0.06 | -0.03 |
| 4 | 1346 | 0.227 | 0.047 | 0.284 | 0.094 | -0.057 | -0.077 | -0.035 |
| 5 | 1345 | 0.397 | 0.097 | 0.458 | 0.133 | -0.061 | -0.08 | -0.04 |
| 6 | 1336 | 0.415 | 0.117 | 0.462 | 0.148 | -0.047 | -0.066 | -0.028 |
| 8 | 1278 | 0.367 | 0.077 | 0.374 | 0.084 | -0.007 | -0.026 | 0.011 |

## E23: threshold reset from 10 successful attempts of each new robot (50 random draws), per held-out policy

| t | policy | setup_detection | setup_false_alarms | setup_fa_p10 | setup_fa_p90 | training_thr_detection | training_thr_false_alarms |
|---|---|---|---|---|---|---|---|
| 2 | act | 0.546 | 0.194 | 0.053 | 0.339 | 0.118 | 0.0 |
| 2 | diffusion | 0.128 | 0.186 | 0.0 | 0.421 | 0.62 | 0.569 |
| 2 | pi0 | 0.487 | 0.192 | 0.036 | 0.417 | 0.109 | 0.0 |
| 2 | pi0.5 | 0.328 | 0.176 | 0.048 | 0.355 | 0.119 | 0.063 |
| 2 | smolvla | 0.222 | 0.176 | 0.054 | 0.317 | 0.062 | 0.0 |
| 4 | act | 0.56 | 0.168 | 0.053 | 0.265 | 0.272 | 0.046 |
| 4 | diffusion | 0.359 | 0.174 | 0.044 | 0.326 | 0.478 | 0.228 |
| 4 | pi0 | 0.496 | 0.165 | 0.052 | 0.327 | 0.238 | 0.024 |
| 4 | pi0.5 | 0.41 | 0.183 | 0.06 | 0.345 | 0.278 | 0.084 |
| 4 | smolvla | 0.195 | 0.142 | 0.0 | 0.343 | 0.193 | 0.171 |
| 5 | act | 0.604 | 0.174 | 0.036 | 0.323 | 0.504 | 0.091 |
| 5 | diffusion | 0.305 | 0.191 | 0.07 | 0.286 | 0.674 | 0.322 |
| 5 | pi0 | 0.519 | 0.197 | 0.064 | 0.382 | 0.442 | 0.106 |
| 5 | pi0.5 | 0.528 | 0.184 | 0.071 | 0.305 | 0.452 | 0.103 |
| 5 | smolvla | 0.428 | 0.185 | 0.029 | 0.3 | 0.281 | 0.114 |
| 6 | act | 0.72 | 0.202 | 0.041 | 0.333 | 0.421 | 0.035 |
| 6 | diffusion | 0.428 | 0.194 | 0.047 | 0.372 | 0.614 | 0.404 |
| 6 | pi0 | 0.591 | 0.174 | 0.038 | 0.313 | 0.612 | 0.15 |
| 6 | pi0.5 | 0.427 | 0.168 | 0.048 | 0.304 | 0.405 | 0.109 |
| 6 | smolvla | 0.409 | 0.133 | 0.03 | 0.245 | 0.343 | 0.087 |
| 8 | act | 0.553 | 0.179 | 0.031 | 0.347 | 0.175 | 0.0 |
| 8 | diffusion | 0.216 | 0.169 | 0.098 | 0.253 | 0.543 | 0.402 |
| 8 | pi0 | 0.655 | 0.164 | 0.044 | 0.296 | 0.432 | 0.025 |
| 8 | pi0.5 | 0.618 | 0.181 | 0.049 | 0.286 | 0.424 | 0.034 |
| 8 | smolvla | 0.703 | 0.164 | 0.0 | 0.321 | 0.39 | 0.0 |

Mean over the 5 policies:

| t | setup_detection | setup_false_alarms | training_thr_detection | training_thr_false_alarms |
|---|---|---|---|---|
| 2 | 0.342 | 0.185 | 0.206 | 0.126 |
| 4 | 0.404 | 0.166 | 0.292 | 0.11 |
| 5 | 0.477 | 0.186 | 0.471 | 0.147 |
| 6 | 0.515 | 0.175 | 0.479 | 0.157 |
| 8 | 0.549 | 0.171 | 0.393 | 0.092 |

## Verdicts (rules fixed in the analysis plan before running)

- **E22: no gain, keep GBT+gripper alone.** At 5 s the vote catches fewer failures (39.7% vs 45.8%, difference
  -6.1 [-8.0, -4.0]) with fewer false alarms (9.7% vs 13.3%). The vote is more cautious, not better: it fails the
  pre-registered test (more detection at no more false alarms).
- **E23: does not help with 10 setup attempts.** A threshold from only 10 successes is too noisy: the false-alarm
  rate averages 18.6% at 5 s (vs 14.7% with the training-policy threshold) and varies from about 3% to 32% between
  draws. Diffusion's false alarms drop (32% -> 19%) but its detection halves (67% -> 31%). Conclusion for the
  report: per-robot recalibration needs more than 10 successful attempts; how many is future work (not tried
  here, to avoid fitting the dev data).
