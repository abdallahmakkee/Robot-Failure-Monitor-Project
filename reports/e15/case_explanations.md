# E15 case studies: the sensors behind each alarm

Random forest, full sensors, 2.25 s (step 45), each case scored by its own held-out fold model (rebuilt from task 02's saved settings; every rebuilt score matches `cases.csv`). Contributions are path contributions of the forest: base rate + contributions = score. Positive = pushed towards failure. Threshold for 5% false alarms is about 0.78-0.80 depending on the fold.

Failure types come from the automatic can-height rule. The task 06 replay check (set up by Rasha, 30 clips watched blind by Christia) agreed on only 22 of 30 and confirmed only 4 of 10 automatic "lifted then dropped" as real drops (`reports/task06/label_check.md`). None of the 5 missed failures below was in the watched sample, so "lifted then dropped" is an unverified automatic label: they are confident misses, not confirmed drops. The sensor contributions come from recorded states and do not depend on the label.

## Per-sensor summary (sum of contributions)

| case | id | score | arm joints (angles and speeds) | camera: can position / can-to-hand | commanded hand motion | gripper (fingers and command) | hand position |
|---|---|---|---|---|---|---|---|
| missed failure (lowest score) | demo_2760 | 0.02 | -0.03 | -0.41 | -0.02 | -0.01 | -0.00 |
| missed failure (lowest score) | demo_3020 | 0.03 | -0.01 | -0.41 | -0.04 | +0.01 | -0.02 |
| missed failure (lowest score) | demo_3265 | 0.05 | -0.00 | -0.39 | -0.04 | -0.01 | -0.02 |
| missed failure (lowest score) | demo_3059 | 0.05 | -0.02 | -0.40 | -0.01 | -0.00 | -0.02 |
| missed failure (lowest score) | demo_3867 | 0.06 | +0.00 | -0.39 | -0.01 | -0.03 | -0.02 |
| false alarm (highest score) | demo_2986 | 0.93 | +0.02 | +0.33 | +0.04 | +0.03 | +0.01 |
| false alarm (highest score) | demo_3858 | 0.93 | +0.02 | +0.31 | +0.06 | +0.05 | -0.00 |
| false alarm (highest score) | demo_2842 | 0.93 | +0.01 | +0.30 | +0.08 | +0.03 | +0.01 |
| false alarm (highest score) | demo_3717 | 0.92 | +0.02 | +0.31 | +0.04 | +0.05 | -0.00 |
| false alarm (highest score) | demo_3610 | 0.90 | -0.01 | +0.29 | +0.05 | +0.06 | +0.01 |

## demo_2760 (missed failure (lowest score), checkpoint 9, lifted then dropped)

Score 0.023 = base 0.500 + contributions -0.477.

| towards failure | push | towards success | push |
|---|---|---|---|
| commanded hand move z: lowest (-0.991) | +0.003 | can height: value at 2.25 s (1.05) | -0.157 |
| can-to-hand offset y: lowest (-0.0567) | +0.002 | can height: change since start (0.189) | -0.153 |
| hand height: lowest (0.829) | +0.002 | can height: highest (1.05) | -0.048 |
| commanded hand turn z: lowest (-0.726) | +0.001 | can height: average (0.888) | -0.021 |
| can position x: value at 2.25 s (0.112) | +0.001 | can height: variation (0.0631) | -0.013 |

## demo_3020 (missed failure (lowest score), checkpoint 10, lifted then dropped)

Score 0.032 = base 0.503 + contributions -0.470.

| towards failure | push | towards success | push |
|---|---|---|---|
| gripper finger 1 opening: highest (0.0427) | +0.010 | can height: highest (1.18) | -0.102 |
| joint 6 angle: change since start (0.539) | +0.004 | can height: change since start (0.319) | -0.095 |
| joint 6 angle: value at 2.25 s (3.48) | +0.002 | can height: value at 2.25 s (1.18) | -0.088 |
| joint 6 speed: change since start (-0.836) | +0.002 | can height: average (0.946) | -0.088 |
| joint 6 angle: variation (0.257) | +0.001 | can height: variation (0.115) | -0.024 |

## demo_3265 (missed failure (lowest score), checkpoint 10, lifted then dropped)

Score 0.047 = base 0.503 + contributions -0.456.

| towards failure | push | towards success | push |
|---|---|---|---|
| joint 2 angle: average (1) | +0.006 | can height: highest (1.12) | -0.102 |
| joint 6 angle: change since start (0.631) | +0.004 | can height: change since start (0.264) | -0.095 |
| can-to-hand offset x: change since start (-0.239) | +0.003 | can height: value at 2.25 s (1.12) | -0.088 |
| joint 6 angle: value at 2.25 s (3.56) | +0.003 | can height: average (0.912) | -0.078 |
| commanded hand turn x: variation (0.654) | +0.002 | can height: variation (0.0847) | -0.024 |

## demo_3059 (missed failure (lowest score), checkpoint 10, lifted then dropped)

Score 0.053 = base 0.503 + contributions -0.449.

| towards failure | push | towards success | push |
|---|---|---|---|
| commanded hand move y: highest (1) | +0.029 | can height: highest (1.16) | -0.102 |
| gripper finger 1 opening: value at 2.25 s (0.039) | +0.004 | can height: change since start (0.302) | -0.095 |
| joint 4 speed: change since start (0.0336) | +0.002 | can height: value at 2.25 s (1.16) | -0.088 |
| joint 1 speed: lowest (-0.674) | +0.002 | can height: average (0.903) | -0.082 |
| joint 1 angle: highest (0.0353) | +0.001 | can height: variation (0.088) | -0.024 |

## demo_3867 (missed failure (lowest score), checkpoint 12, lifted then dropped)

Score 0.055 = base 0.503 + contributions -0.448.

| towards failure | push | towards success | push |
|---|---|---|---|
| can position x: value at 2.25 s (0.21) | +0.009 | can height: value at 2.25 s (1.19) | -0.154 |
| joint 2 angle: change since start (1.08) | +0.006 | can height: change since start (0.33) | -0.127 |
| hand position x: value at 2.25 s (0.206) | +0.006 | can height: highest (1.21) | -0.076 |
| gripper finger 2 opening: lowest (-0.041) | +0.004 | gripper open/close command: value at 2.25 s (0.997) | -0.027 |
| joint 7 angle: value at 2.25 s (1.92) | +0.004 | can height: variation (0.133) | -0.018 |

## demo_2986 (false alarm (highest score), checkpoint 9, success)

Score 0.931 = base 0.500 + contributions +0.431.

| towards failure | push | towards success | push |
|---|---|---|---|
| can height: value at 2.25 s (0.866) | +0.117 | commanded hand move y: lowest (-0.999) | -0.010 |
| can height: change since start (0.00576) | +0.111 | can-to-hand distance: change since start (-0.267) | -0.004 |
| can-to-hand distance: value at 2.25 s (0.0994) | +0.038 | commanded hand turn z: highest (0.97) | -0.003 |
| can height: highest (0.883) | +0.030 | joint 7 speed: variation (2.57) | -0.003 |
| gripper open/close command: value at 2.25 s (-0.981) | +0.025 | joint 7 speed: lowest (-3.66) | -0.003 |

## demo_3858 (false alarm (highest score), checkpoint 12, success)

Score 0.930 = base 0.503 + contributions +0.427.

| towards failure | push | towards success | push |
|---|---|---|---|
| can height: value at 2.25 s (0.86) | +0.100 | gripper open/close command: lowest (-0.977) | -0.007 |
| can height: change since start (6.36e-05) | +0.081 | hand height: lowest (0.953) | -0.004 |
| can height: highest (0.86) | +0.043 | joint 1 speed: lowest (-1.24) | -0.004 |
| gripper open/close command: value at 2.25 s (-0.145) | +0.042 | commanded hand turn x: variation (0.499) | -0.003 |
| can-to-hand distance: value at 2.25 s (0.173) | +0.041 | hand height: variation (0.0138) | -0.003 |

## demo_2842 (false alarm (highest score), checkpoint 9, success)

Score 0.930 = base 0.500 + contributions +0.430.

| towards failure | push | towards success | push |
|---|---|---|---|
| can height: value at 2.25 s (0.86) | +0.117 | joint 4 speed: value at 2.25 s (1.53) | -0.007 |
| can height: change since start (7.54e-05) | +0.114 | can-to-hand distance: lowest (0.00708) | -0.006 |
| can height: highest (0.892) | +0.030 | can-to-hand offset x: value at 2.25 s (0.00156) | -0.006 |
| gripper open/close command: value at 2.25 s (-0.848) | +0.020 | joint 5 speed: value at 2.25 s (-1.59) | -0.005 |
| can-to-hand distance: change since start (-0.219) | +0.016 | can-to-hand offset x: lowest (-0.00847) | -0.005 |

## demo_3717 (false alarm (highest score), checkpoint 12, success)

Score 0.918 = base 0.503 + contributions +0.414.

| towards failure | push | towards success | push |
|---|---|---|---|
| can height: value at 2.25 s (0.86) | +0.100 | commanded hand turn z: change since start (1.39) | -0.027 |
| can height: change since start (5.6e-05) | +0.081 | hand height: lowest (0.956) | -0.004 |
| gripper open/close command: value at 2.25 s (-0.853) | +0.043 | joint 1 speed: highest (0.819) | -0.003 |
| can height: highest (0.86) | +0.042 | gripper finger 1 opening: highest (0.0397) | -0.003 |
| can-to-hand distance: value at 2.25 s (0.133) | +0.035 | gripper finger 2 opening: average (-0.0387) | -0.003 |

## demo_3610 (false alarm (highest score), checkpoint 12, success)

Score 0.905 = base 0.503 + contributions +0.401.

| towards failure | push | towards success | push |
|---|---|---|---|
| can height: value at 2.25 s (0.86) | +0.100 | commanded hand move x: value at 2.25 s (0.99) | -0.009 |
| can height: change since start (5.29e-05) | +0.081 | joint 1 speed: value at 2.25 s (-0.954) | -0.009 |
| gripper open/close command: value at 2.25 s (-0.834) | +0.045 | commanded hand turn x: change since start (1.86) | -0.007 |
| can height: highest (0.86) | +0.042 | joint 1 speed: change since start (-0.954) | -0.006 |
| can-to-hand distance: value at 2.25 s (0.05) | +0.033 | hand height: lowest (0.9) | -0.004 |

