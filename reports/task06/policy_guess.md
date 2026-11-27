# Task 06: can a classifier guess the policy from the first seconds? (development data)

Balanced accuracy of guessing which policy made an attempt (Can: 4 development checkpoints, chance 0.25; real arm: 5 policies, chance 0.20), 5-fold stratified, mean of 3 seeds, 95% bootstrap interval. Same rows and features as the monitors.

Independent check of E6 (logistic regression): same number of attempts at every time: **True**; largest difference from E6's saved number: **0.000**.

| dataset | sensors | time | attempts | logistic regression (95% CI) | random forest (95% CI) | verdict (forest) |
|---|---|---|---|---|---|---|
| robomimic | cheap | 0.75 s | 960 | 0.71 (0.68-0.74) | 0.78 (0.75-0.80) | well above chance |
| robomimic | cheap | 1.5 s | 960 | 0.69 (0.66-0.72) | 0.72 (0.68-0.74) | well above chance |
| robomimic | cheap | 2.25 s | 960 | 0.64 (0.62-0.68) | 0.66 (0.63-0.69) | well above chance |
| robomimic | cheap | 3 s | 922 | 0.63 (0.59-0.65) | 0.63 (0.59-0.65) | well above chance |
| robomimic | full | 0.75 s | 960 | 0.73 (0.71-0.76) | 0.80 (0.77-0.82) | well above chance |
| robomimic | full | 1.5 s | 960 | 0.70 (0.68-0.74) | 0.74 (0.71-0.77) | well above chance |
| robomimic | full | 2.25 s | 960 | 0.66 (0.62-0.68) | 0.67 (0.64-0.69) | well above chance |
| robomimic | full | 3 s | 922 | 0.63 (0.60-0.66) | 0.63 (0.59-0.65) | well above chance |
| armnetbench | cheap | 2 s | 1346 | 0.85 (0.83-0.87) | 0.89 (0.86-0.90) | well above chance |
| armnetbench | cheap | 4 s | 1346 | 0.81 (0.79-0.84) | 0.89 (0.87-0.90) | well above chance |
| armnetbench | cheap | 5 s | 1345 | 0.80 (0.78-0.82) | 0.86 (0.83-0.87) | well above chance |
| armnetbench | cheap | 6 s | 1336 | 0.79 (0.77-0.81) | 0.85 (0.83-0.87) | well above chance |
| armnetbench | cheap | 8 s | 1278 | 0.78 (0.75-0.80) | 0.84 (0.82-0.86) | well above chance |
