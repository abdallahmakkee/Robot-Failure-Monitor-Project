# E5: random split vs leave-one-policy-out (development data only)

Logistic regression, C = 1, balanced class weights, nothing tuned, so only the split differs.
Random split: 5-fold stratified, 3 seeds. Leave-one-policy-out: the protocol every other result uses.
Gap = pooled ROC-AUC (random) minus pooled ROC-AUC (leave-one-policy-out), paired DeLong. "Large" = at least 0.05 with the 95% interval above 0 for all 3 seeds (dated plan note, Nov 27).

## Headline

| Dataset | Sensors | Time | Random AUC (3 seeds) | Leave-one-policy-out AUC | Held-out policies | Gap (95% CI, per seed) | Verdict |
|---|---|---|---|---|---|---|---|
| Simulator (Can) | cheap | 2.25 s | 0.877-0.879 | 0.831 | 0.70-0.87 | +0.048 (+0.033 to +0.063); +0.046 (+0.030 to +0.061); +0.047 (+0.031 to +0.062) | small gap |
| Simulator (Can) | full | 2.25 s | 0.881-0.887 | 0.851 | 0.73-0.88 | +0.031 (+0.018 to +0.045); +0.030 (+0.016 to +0.043); +0.036 (+0.022 to +0.050) | small gap |
| Real arm | cheap | 5 s | 0.809-0.818 | 0.734 | 0.64-0.84 | +0.075 (+0.057 to +0.094); +0.082 (+0.063 to +0.100); +0.084 (+0.066 to +0.102) | large gap |

Pre-registered outcome (plan, E5): a large gap confirms why only unseen-policy splits are used; a small gap on Can means the policy shortcut is weaker there, which is reported with no change to the protocol.

## Every prediction time

| dataset | tier | t | auc_random | auc_lopo | gap_mean | gap_ci_low_min | n |
|---|---|---|---|---|---|---|---|
| robomimic | cheap | 15 | 0.722 | 0.573 | 0.148 | 0.118 | 960 |
| robomimic | cheap | 30 | 0.805 | 0.751 | 0.055 | 0.033 | 960 |
| robomimic | cheap | 45 | 0.878 | 0.831 | 0.047 | 0.03 | 960 |
| robomimic | cheap | 60 | 0.896 | 0.864 | 0.032 | 0.006 | 922 |
| robomimic | full | 15 | 0.728 | 0.569 | 0.159 | 0.125 | 960 |
| robomimic | full | 30 | 0.815 | 0.751 | 0.065 | 0.043 | 960 |
| robomimic | full | 45 | 0.883 | 0.851 | 0.032 | 0.016 | 960 |
| robomimic | full | 60 | 0.905 | 0.883 | 0.022 | -0.002 | 922 |
| armnetbench | cheap | 2 | 0.743 | 0.577 | 0.166 | 0.137 | 1346 |
| armnetbench | cheap | 4 | 0.774 | 0.691 | 0.084 | 0.061 | 1346 |
| armnetbench | cheap | 5 | 0.814 | 0.734 | 0.08 | 0.057 | 1345 |
| armnetbench | cheap | 6 | 0.832 | 0.768 | 0.065 | 0.043 | 1336 |
| armnetbench | cheap | 8 | 0.822 | 0.762 | 0.06 | 0.037 | 1278 |

## Inside each policy

ROC-AUC computed inside one policy at a time removes the help a model gets from policies having different failure rates. If the random split's within-policy AUC is close to its pooled AUC, the gain is not only base-rate recognition.

| dataset | tier | policy | split | auc | n | failure_rate |
|---|---|---|---|---|---|---|
| robomimic | cheap | 7 | leave-one-policy-out | 0.702 | 240 | 0.921 |
| robomimic | cheap | 9 | leave-one-policy-out | 0.807 | 240 | 0.567 |
| robomimic | cheap | 10 | leave-one-policy-out | 0.857 | 240 | 0.558 |
| robomimic | cheap | 12 | leave-one-policy-out | 0.868 | 240 | 0.325 |
| robomimic | cheap | 7 | random | 0.724 | 240 | 0.921 |
| robomimic | cheap | 9 | random | 0.822 | 240 | 0.567 |
| robomimic | cheap | 10 | random | 0.91 | 240 | 0.558 |
| robomimic | cheap | 12 | random | 0.879 | 240 | 0.325 |
| robomimic | full | 7 | leave-one-policy-out | 0.735 | 240 | 0.921 |
| robomimic | full | 9 | leave-one-policy-out | 0.82 | 240 | 0.567 |
| robomimic | full | 10 | leave-one-policy-out | 0.879 | 240 | 0.558 |
| robomimic | full | 12 | leave-one-policy-out | 0.873 | 240 | 0.325 |
| robomimic | full | 7 | random | 0.74 | 240 | 0.921 |
| robomimic | full | 9 | random | 0.835 | 240 | 0.567 |
| robomimic | full | 10 | random | 0.899 | 240 | 0.558 |
| robomimic | full | 12 | random | 0.888 | 240 | 0.325 |
| armnetbench | cheap | act | leave-one-policy-out | 0.836 | 320 | 0.794 |
| armnetbench | cheap | diffusion | leave-one-policy-out | 0.714 | 237 | 0.776 |
| armnetbench | cheap | pi0 | leave-one-policy-out | 0.707 | 234 | 0.628 |
| armnetbench | cheap | pi0.5 | leave-one-policy-out | 0.691 | 235 | 0.536 |
| armnetbench | cheap | smolvla | leave-one-policy-out | 0.639 | 319 | 0.859 |
| armnetbench | cheap | act | random | 0.879 | 320 | 0.794 |
| armnetbench | cheap | diffusion | random | 0.802 | 237 | 0.776 |
| armnetbench | cheap | pi0 | random | 0.759 | 234 | 0.628 |
| armnetbench | cheap | pi0.5 | random | 0.716 | 235 | 0.536 |
| armnetbench | cheap | smolvla | random | 0.814 | 319 | 0.859 |

Plot: `e5_random_split.png`. Lockbox not read.
