# E4: within-policy upper bound (development data only)

GBT refit inside each checkpoint or policy (5-fold x 3 seeds, task 07 settings) against the best rule; the unseen-policy gain uses the saved leave-one-policy-out scores on the same attempts. Gains are ROC-AUC differences inside a policy, averaged over policies. Dated plan note, Nov 28.

## Headline

| Dataset | Sensors | Time | Best rule | Gain within policy | Gain on an unseen policy | Difference (95% CI) | Verdict |
|---|---|---|---|---|---|---|---|
| Simulator (Can) | cheap | 2.25 s | R11 | +0.036 | +0.057 | -0.021 (-0.054 to +0.008) | similar |
| Simulator (Can) | full | 2.25 s | R5 | +0.105 | +0.129 | -0.024 (-0.060 to +0.010) | similar |
| Real arm | cheap | 5 s | R1 | +0.239 | +0.167 | +0.072 (+0.036 to +0.108) | much larger within policy |

Pre-registered outcomes: much larger within policy means a new policy costs most of the gain, so retrain per policy; similar means the monitor transfers.

## Every time

| dataset | tier | t | rule | gain_within | gain_unseen | difference | ci_low | ci_high | n_policies | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| robomimic | cheap | 15 | R1 | 0.109 | 0.002 | 0.107 | 0.04 | 0.176 | 4 | much larger within policy |
| robomimic | cheap | 30 | R11 | 0.14 | 0.125 | 0.015 | -0.033 | 0.062 | 4 | similar |
| robomimic | cheap | 45 | R11 | 0.036 | 0.057 | -0.021 | -0.054 | 0.008 | 4 | similar |
| robomimic | cheap | 60 | R11 | 0.154 | 0.163 | -0.008 | -0.04 | 0.017 | 4 | similar |
| robomimic | full | 15 | R1 | 0.121 | 0.041 | 0.08 | 0.01 | 0.145 | 4 | much larger within policy |
| robomimic | full | 30 | R5 | 0.075 | 0.074 | 0.001 | -0.046 | 0.047 | 4 | similar |
| robomimic | full | 45 | R5 | 0.105 | 0.129 | -0.024 | -0.06 | 0.01 | 4 | similar |
| robomimic | full | 60 | R5 | 0.055 | 0.088 | -0.032 | -0.061 | -0.009 | 4 | similar |
| armnetbench | cheap | 2 | R11 | 0.288 | 0.162 | 0.126 | 0.09 | 0.161 | 5 | much larger within policy |
| armnetbench | cheap | 4 | S1 | 0.144 | 0.071 | 0.073 | 0.04 | 0.108 | 5 | much larger within policy |
| armnetbench | cheap | 5 | R1 | 0.239 | 0.167 | 0.072 | 0.036 | 0.108 | 5 | much larger within policy |
| armnetbench | cheap | 6 | R10 | 0.184 | 0.126 | 0.058 | 0.03 | 0.086 | 5 | much larger within policy |
| armnetbench | cheap | 8 | R10 | 0.237 | 0.156 | 0.08 | 0.047 | 0.116 | 5 | much larger within policy |

## Every policy

| dataset | tier | t | policy | n | failures | rule | auc_gbt_within | auc_gbt_unseen | auc_rule | gain_within | gain_unseen | difference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| robomimic | cheap | 15 | 10 | 240 | 134 | R1 | 0.711 | 0.649 | 0.673 | 0.038 | -0.025 | 0.063 |
| robomimic | cheap | 15 | 12 | 240 | 78 | R1 | 0.677 | 0.58 | 0.527 | 0.151 | 0.053 | 0.098 |
| robomimic | cheap | 15 | 7 | 240 | 221 | R1 | 0.615 | 0.5 | 0.606 | 0.009 | -0.106 | 0.115 |
| robomimic | cheap | 15 | 9 | 240 | 136 | R1 | 0.742 | 0.588 | 0.504 | 0.239 | 0.085 | 0.154 |
| robomimic | cheap | 30 | 10 | 240 | 134 | R11 | 0.792 | 0.82 | 0.633 | 0.159 | 0.187 | -0.028 |
| robomimic | cheap | 30 | 12 | 240 | 78 | R11 | 0.826 | 0.8 | 0.687 | 0.139 | 0.113 | 0.026 |
| robomimic | cheap | 30 | 7 | 240 | 221 | R11 | 0.595 | 0.615 | 0.594 | 0.001 | 0.021 | -0.02 |
| robomimic | cheap | 30 | 9 | 240 | 136 | R11 | 0.816 | 0.731 | 0.553 | 0.263 | 0.178 | 0.085 |
| robomimic | cheap | 45 | 10 | 240 | 134 | R11 | 0.906 | 0.918 | 0.87 | 0.036 | 0.048 | -0.012 |
| robomimic | cheap | 45 | 12 | 240 | 78 | R11 | 0.902 | 0.862 | 0.789 | 0.113 | 0.074 | 0.04 |
| robomimic | cheap | 45 | 7 | 240 | 221 | R11 | 0.588 | 0.705 | 0.638 | -0.05 | 0.067 | -0.117 |
| robomimic | cheap | 45 | 9 | 240 | 136 | R11 | 0.842 | 0.837 | 0.797 | 0.045 | 0.04 | 0.005 |
| robomimic | cheap | 60 | 10 | 236 | 134 | R11 | 0.921 | 0.949 | 0.788 | 0.133 | 0.161 | -0.029 |
| robomimic | cheap | 60 | 12 | 215 | 78 | R11 | 0.926 | 0.87 | 0.687 | 0.239 | 0.182 | 0.056 |
| robomimic | cheap | 60 | 7 | 240 | 221 | R11 | 0.679 | 0.742 | 0.612 | 0.067 | 0.13 | -0.063 |
| robomimic | cheap | 60 | 9 | 231 | 136 | R11 | 0.888 | 0.887 | 0.709 | 0.18 | 0.178 | 0.002 |
| robomimic | full | 15 | 10 | 240 | 134 | R1 | 0.741 | 0.675 | 0.673 | 0.068 | 0.001 | 0.066 |
| robomimic | full | 15 | 12 | 240 | 78 | R1 | 0.687 | 0.619 | 0.527 | 0.16 | 0.092 | 0.068 |
| robomimic | full | 15 | 7 | 240 | 221 | R1 | 0.624 | 0.562 | 0.606 | 0.018 | -0.045 | 0.062 |
| robomimic | full | 15 | 9 | 240 | 136 | R1 | 0.743 | 0.62 | 0.504 | 0.24 | 0.117 | 0.123 |
| robomimic | full | 30 | 10 | 240 | 134 | R5 | 0.82 | 0.836 | 0.768 | 0.052 | 0.068 | -0.016 |
| robomimic | full | 30 | 12 | 240 | 78 | R5 | 0.845 | 0.813 | 0.69 | 0.154 | 0.122 | 0.032 |
| robomimic | full | 30 | 7 | 240 | 221 | R5 | 0.575 | 0.643 | 0.658 | -0.083 | -0.015 | -0.068 |
| robomimic | full | 30 | 9 | 240 | 136 | R5 | 0.825 | 0.768 | 0.649 | 0.176 | 0.119 | 0.057 |
| robomimic | full | 45 | 10 | 240 | 134 | R5 | 0.918 | 0.918 | 0.84 | 0.078 | 0.078 | -0.0 |
| robomimic | full | 45 | 12 | 240 | 78 | R5 | 0.897 | 0.871 | 0.743 | 0.154 | 0.128 | 0.026 |
| robomimic | full | 45 | 7 | 240 | 221 | R5 | 0.612 | 0.719 | 0.595 | 0.017 | 0.124 | -0.107 |
| robomimic | full | 45 | 9 | 240 | 136 | R5 | 0.853 | 0.866 | 0.682 | 0.17 | 0.184 | -0.014 |
| robomimic | full | 60 | 10 | 236 | 134 | R5 | 0.92 | 0.952 | 0.892 | 0.028 | 0.06 | -0.032 |
| robomimic | full | 60 | 12 | 215 | 78 | R5 | 0.928 | 0.895 | 0.802 | 0.125 | 0.093 | 0.032 |
| robomimic | full | 60 | 7 | 240 | 221 | R5 | 0.694 | 0.825 | 0.717 | -0.023 | 0.108 | -0.131 |
| robomimic | full | 60 | 9 | 231 | 136 | R5 | 0.897 | 0.895 | 0.806 | 0.091 | 0.089 | 0.002 |
| armnetbench | cheap | 2 | act | 321 | 254 | R11 | 0.908 | 0.785 | 0.418 | 0.49 | 0.367 | 0.123 |
| armnetbench | cheap | 2 | diffusion | 237 | 184 | R11 | 0.792 | 0.533 | 0.53 | 0.262 | 0.003 | 0.259 |
| armnetbench | cheap | 2 | pi0 | 234 | 147 | R11 | 0.708 | 0.718 | 0.361 | 0.347 | 0.357 | -0.01 |
| armnetbench | cheap | 2 | pi0.5 | 235 | 126 | R11 | 0.718 | 0.649 | 0.581 | 0.137 | 0.068 | 0.07 |
| armnetbench | cheap | 2 | smolvla | 319 | 274 | R11 | 0.792 | 0.605 | 0.588 | 0.204 | 0.016 | 0.187 |
| armnetbench | cheap | 4 | act | 321 | 254 | S1 | 0.911 | 0.784 | 0.741 | 0.17 | 0.043 | 0.127 |
| armnetbench | cheap | 4 | diffusion | 237 | 184 | S1 | 0.864 | 0.762 | 0.681 | 0.184 | 0.081 | 0.102 |
| armnetbench | cheap | 4 | pi0 | 234 | 147 | S1 | 0.789 | 0.756 | 0.567 | 0.222 | 0.189 | 0.033 |
| armnetbench | cheap | 4 | pi0.5 | 235 | 126 | S1 | 0.73 | 0.727 | 0.675 | 0.055 | 0.052 | 0.003 |
| armnetbench | cheap | 4 | smolvla | 319 | 274 | S1 | 0.701 | 0.601 | 0.61 | 0.091 | -0.01 | 0.1 |
| armnetbench | cheap | 5 | act | 320 | 254 | R1 | 0.911 | 0.825 | 0.566 | 0.344 | 0.259 | 0.086 |
| armnetbench | cheap | 5 | diffusion | 237 | 184 | R1 | 0.866 | 0.695 | 0.627 | 0.239 | 0.068 | 0.171 |
| armnetbench | cheap | 5 | pi0 | 234 | 147 | R1 | 0.75 | 0.826 | 0.496 | 0.255 | 0.33 | -0.075 |
| armnetbench | cheap | 5 | pi0.5 | 235 | 126 | R1 | 0.757 | 0.696 | 0.528 | 0.23 | 0.168 | 0.061 |
| armnetbench | cheap | 5 | smolvla | 319 | 274 | R1 | 0.83 | 0.715 | 0.704 | 0.126 | 0.011 | 0.115 |
| armnetbench | cheap | 6 | act | 313 | 254 | R10 | 0.923 | 0.855 | 0.686 | 0.236 | 0.169 | 0.068 |
| armnetbench | cheap | 6 | diffusion | 237 | 184 | R10 | 0.854 | 0.699 | 0.635 | 0.218 | 0.064 | 0.154 |
| armnetbench | cheap | 6 | pi0 | 234 | 147 | R10 | 0.806 | 0.85 | 0.763 | 0.043 | 0.087 | -0.044 |
| armnetbench | cheap | 6 | pi0.5 | 235 | 126 | R10 | 0.81 | 0.785 | 0.677 | 0.133 | 0.108 | 0.025 |
| armnetbench | cheap | 6 | smolvla | 317 | 274 | R10 | 0.904 | 0.818 | 0.618 | 0.286 | 0.2 | 0.086 |
| armnetbench | cheap | 8 | act | 294 | 252 | R10 | 0.933 | 0.849 | 0.457 | 0.477 | 0.393 | 0.084 |
| armnetbench | cheap | 8 | diffusion | 234 | 184 | R10 | 0.842 | 0.581 | 0.552 | 0.29 | 0.029 | 0.261 |
| armnetbench | cheap | 8 | pi0 | 224 | 146 | R10 | 0.851 | 0.832 | 0.825 | 0.026 | 0.007 | 0.019 |
| armnetbench | cheap | 8 | pi0.5 | 216 | 125 | R10 | 0.769 | 0.785 | 0.684 | 0.085 | 0.101 | -0.016 |
| armnetbench | cheap | 8 | smolvla | 310 | 272 | R10 | 0.885 | 0.831 | 0.58 | 0.305 | 0.251 | 0.054 |

Plot: `e4_within_policy.png`. Lockbox not read.
