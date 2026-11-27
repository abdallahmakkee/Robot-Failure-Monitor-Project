# E13: imperfect sensors (simulator, development data only)

How it was run: dated note under E13 in the analysis plan. 2.25 s, 5% false alarms, task 03's random forests trained on clean data; only test inputs corrupted (Rasha's wrapper, frozen settings). Pass = detection with faults / clean detection >= 0.90 on the same attempts. A5 at its validation-chosen budget (0%) never uses the camera, so it is not the test.

## Realistic setting, fill = hold (headline)

**Headline: A1@10%: PASS (1.00), full_only@100%: PASS (1.09).**

| method | budget | detection | detection_clean | ratio | ratio_ci_low | ratio_ci_high | false_alarm_rate | tracking_share | no_frame_share | passes |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.1 | 0.42 | 0.418 | 1.004 | 0.971 | 1.038 | 0.082 | 0.108 | 0.0 | True |
| A1 | 0.3 | 0.452 | 0.439 | 1.028 | 0.98 | 1.083 | 0.084 | 0.346 | 0.0 | True |
| A1 | 0.5 | 0.494 | 0.457 | 1.081 | 1.022 | 1.147 | 0.097 | 0.536 | 0.0 | True |
| A5 | 0.1 | 0.392 | 0.381 | 1.028 | 0.991 | 1.068 | 0.069 | 0.089 | 0.0 | True |
| A5 | 0.3 | 0.402 | 0.39 | 1.032 | 0.982 | 1.082 | 0.082 | 0.283 | 0.0 | True |
| A5 | 0.5 | 0.431 | 0.413 | 1.043 | 0.996 | 1.092 | 0.087 | 0.454 | 0.0 | True |
| cheap_only | 0.0 | 0.366 | 0.366 | 1.0 | 1.0 | 1.0 | 0.074 | 0.0 | 0.0 | True |
| full_only | 1.0 | 0.503 | 0.462 | 1.087 | 1.019 | 1.16 | 0.097 | 1.0 | 0.0 | True |

### Sweep (one factor at a time, others at realistic), fill = hold

| factor | value | method | budget | detection | ratio | ratio_ci_low | ratio_ci_high | false_alarm_rate | passes |
|---|---|---|---|---|---|---|---|---|---|
| delay_ms | 0.0 | A1 | 0.1 | 0.415 | 0.992 | 0.969 | 1.014 | 0.077 | True |
| delay_ms | 0.0 | full_only | 1.0 | 0.478 | 1.034 | 0.989 | 1.085 | 0.092 | True |
| delay_ms | 100.0 | A1 | 0.1 | 0.413 | 0.987 | 0.958 | 1.017 | 0.074 | True |
| delay_ms | 100.0 | full_only | 1.0 | 0.469 | 1.015 | 0.961 | 1.071 | 0.087 | True |
| delay_ms | 200.0 | A1 | 0.1 | 0.42 | 1.004 | 0.975 | 1.036 | 0.082 | True |
| delay_ms | 200.0 | full_only | 1.0 | 0.503 | 1.087 | 1.022 | 1.164 | 0.097 | True |
| delay_ms | 300.0 | A1 | 0.1 | 0.417 | 0.996 | 0.966 | 1.028 | 0.082 | True |
| delay_ms | 300.0 | full_only | 1.0 | 0.515 | 1.114 | 1.047 | 1.191 | 0.095 | True |
| drop_rate | 0.0 | A1 | 0.1 | 0.42 | 1.004 | 0.974 | 1.036 | 0.082 | True |
| drop_rate | 0.0 | full_only | 1.0 | 0.494 | 1.068 | 1.008 | 1.13 | 0.097 | True |
| drop_rate | 0.1 | A1 | 0.1 | 0.418 | 1.0 | 0.97 | 1.031 | 0.082 | True |
| drop_rate | 0.1 | full_only | 1.0 | 0.499 | 1.08 | 1.023 | 1.146 | 0.097 | True |
| drop_rate | 0.15 | A1 | 0.1 | 0.42 | 1.004 | 0.973 | 1.038 | 0.082 | True |
| drop_rate | 0.15 | full_only | 1.0 | 0.503 | 1.087 | 1.025 | 1.151 | 0.097 | True |
| drop_rate | 0.3 | A1 | 0.1 | 0.422 | 1.008 | 0.977 | 1.04 | 0.082 | True |
| drop_rate | 0.3 | full_only | 1.0 | 0.504 | 1.091 | 1.03 | 1.156 | 0.1 | True |
| joint_noise_rad | 0.0 | A1 | 0.1 | 0.424 | 1.013 | 0.983 | 1.042 | 0.079 | True |
| joint_noise_rad | 0.0 | full_only | 1.0 | 0.504 | 1.091 | 1.03 | 1.157 | 0.097 | True |
| joint_noise_rad | 0.001 | A1 | 0.1 | 0.42 | 1.004 | 0.972 | 1.038 | 0.082 | True |
| joint_noise_rad | 0.001 | full_only | 1.0 | 0.503 | 1.087 | 1.024 | 1.155 | 0.097 | True |
| joint_noise_rad | 0.005 | A1 | 0.1 | 0.417 | 0.996 | 0.965 | 1.026 | 0.079 | True |
| joint_noise_rad | 0.005 | full_only | 1.0 | 0.501 | 1.084 | 1.024 | 1.154 | 0.097 | True |
| joint_noise_rad | 0.01 | A1 | 0.1 | 0.417 | 0.996 | 0.964 | 1.027 | 0.082 | True |
| joint_noise_rad | 0.01 | full_only | 1.0 | 0.504 | 1.091 | 1.026 | 1.159 | 0.097 | True |
| pos_noise_mm | 0.0 | A1 | 0.1 | 0.418 | 1.0 | 0.972 | 1.026 | 0.079 | True |
| pos_noise_mm | 0.0 | full_only | 1.0 | 0.492 | 1.065 | 1.011 | 1.124 | 0.095 | True |
| pos_noise_mm | 5.0 | A1 | 0.1 | 0.418 | 1.0 | 0.973 | 1.027 | 0.079 | True |
| pos_noise_mm | 5.0 | full_only | 1.0 | 0.506 | 1.095 | 1.038 | 1.163 | 0.1 | True |
| pos_noise_mm | 10.0 | A1 | 0.1 | 0.42 | 1.004 | 0.974 | 1.039 | 0.082 | True |
| pos_noise_mm | 10.0 | full_only | 1.0 | 0.503 | 1.087 | 1.026 | 1.159 | 0.097 | True |
| pos_noise_mm | 20.0 | A1 | 0.1 | 0.404 | 0.966 | 0.927 | 1.0 | 0.079 | True |
| pos_noise_mm | 20.0 | full_only | 1.0 | 0.459 | 0.992 | 0.916 | 1.077 | 0.082 | True |
| rot_noise_deg | 0.0 | A1 | 0.1 | 0.42 | 1.004 | 0.972 | 1.036 | 0.082 | True |
| rot_noise_deg | 0.0 | full_only | 1.0 | 0.503 | 1.087 | 1.019 | 1.156 | 0.097 | True |
| rot_noise_deg | 2.5 | A1 | 0.1 | 0.42 | 1.004 | 0.973 | 1.037 | 0.082 | True |
| rot_noise_deg | 2.5 | full_only | 1.0 | 0.503 | 1.087 | 1.026 | 1.158 | 0.097 | True |
| rot_noise_deg | 5.0 | A1 | 0.1 | 0.42 | 1.004 | 0.971 | 1.035 | 0.082 | True |
| rot_noise_deg | 5.0 | full_only | 1.0 | 0.503 | 1.087 | 1.025 | 1.158 | 0.097 | True |
| rot_noise_deg | 10.0 | A1 | 0.1 | 0.42 | 1.004 | 0.971 | 1.036 | 0.082 | True |
| rot_noise_deg | 10.0 | full_only | 1.0 | 0.503 | 1.087 | 1.028 | 1.15 | 0.097 | True |

Plot: `reports/e13/sweep_hold.png`

## Realistic setting, fill = nan

**Headline: A1@10%: PASS (1.00), full_only@100%: PASS (1.07).**

| method | budget | detection | detection_clean | ratio | ratio_ci_low | ratio_ci_high | false_alarm_rate | tracking_share | no_frame_share | passes |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.1 | 0.418 | 0.418 | 1.0 | 0.97 | 1.034 | 0.082 | 0.108 | 0.0 | True |
| A1 | 0.3 | 0.443 | 0.439 | 1.008 | 0.957 | 1.069 | 0.084 | 0.346 | 0.0 | True |
| A1 | 0.5 | 0.485 | 0.457 | 1.062 | 1.0 | 1.129 | 0.097 | 0.536 | 0.0 | True |
| A5 | 0.1 | 0.394 | 0.381 | 1.032 | 0.991 | 1.074 | 0.069 | 0.089 | 0.0 | True |
| A5 | 0.3 | 0.397 | 0.39 | 1.018 | 0.967 | 1.072 | 0.082 | 0.283 | 0.0 | True |
| A5 | 0.5 | 0.425 | 0.413 | 1.03 | 0.983 | 1.085 | 0.087 | 0.454 | 0.0 | True |
| cheap_only | 0.0 | 0.366 | 0.366 | 1.0 | 1.0 | 1.0 | 0.074 | 0.0 | 0.0 | True |
| full_only | 1.0 | 0.494 | 0.462 | 1.068 | 1.004 | 1.137 | 0.097 | 1.0 | 0.0 | True |

### Sweep (one factor at a time, others at realistic), fill = nan

| factor | value | method | budget | detection | ratio | ratio_ci_low | ratio_ci_high | false_alarm_rate | passes |
|---|---|---|---|---|---|---|---|---|---|
| delay_ms | 0.0 | A1 | 0.1 | 0.415 | 0.992 | 0.969 | 1.014 | 0.077 | True |
| delay_ms | 0.0 | full_only | 1.0 | 0.469 | 1.015 | 0.965 | 1.066 | 0.084 | True |
| delay_ms | 100.0 | A1 | 0.1 | 0.411 | 0.983 | 0.956 | 1.009 | 0.074 | True |
| delay_ms | 100.0 | full_only | 1.0 | 0.466 | 1.008 | 0.955 | 1.065 | 0.082 | True |
| delay_ms | 200.0 | A1 | 0.1 | 0.418 | 1.0 | 0.969 | 1.032 | 0.082 | True |
| delay_ms | 200.0 | full_only | 1.0 | 0.494 | 1.068 | 1.007 | 1.133 | 0.097 | True |
| delay_ms | 300.0 | A1 | 0.1 | 0.415 | 0.992 | 0.96 | 1.022 | 0.079 | True |
| delay_ms | 300.0 | full_only | 1.0 | 0.503 | 1.087 | 1.021 | 1.161 | 0.09 | True |
| drop_rate | 0.0 | A1 | 0.1 | 0.42 | 1.004 | 0.972 | 1.038 | 0.082 | True |
| drop_rate | 0.0 | full_only | 1.0 | 0.49 | 1.061 | 1.0 | 1.123 | 0.097 | True |
| drop_rate | 0.1 | A1 | 0.1 | 0.418 | 1.0 | 0.972 | 1.033 | 0.082 | True |
| drop_rate | 0.1 | full_only | 1.0 | 0.492 | 1.065 | 1.004 | 1.131 | 0.097 | True |
| drop_rate | 0.15 | A1 | 0.1 | 0.418 | 1.0 | 0.97 | 1.033 | 0.082 | True |
| drop_rate | 0.15 | full_only | 1.0 | 0.494 | 1.068 | 1.004 | 1.134 | 0.097 | True |
| drop_rate | 0.3 | A1 | 0.1 | 0.42 | 1.004 | 0.973 | 1.037 | 0.082 | True |
| drop_rate | 0.3 | full_only | 1.0 | 0.499 | 1.08 | 1.015 | 1.141 | 0.1 | True |
| joint_noise_rad | 0.0 | A1 | 0.1 | 0.422 | 1.008 | 0.98 | 1.038 | 0.079 | True |
| joint_noise_rad | 0.0 | full_only | 1.0 | 0.494 | 1.068 | 1.011 | 1.132 | 0.097 | True |
| joint_noise_rad | 0.001 | A1 | 0.1 | 0.418 | 1.0 | 0.969 | 1.03 | 0.082 | True |
| joint_noise_rad | 0.001 | full_only | 1.0 | 0.494 | 1.068 | 1.008 | 1.138 | 0.097 | True |
| joint_noise_rad | 0.005 | A1 | 0.1 | 0.415 | 0.992 | 0.958 | 1.026 | 0.079 | True |
| joint_noise_rad | 0.005 | full_only | 1.0 | 0.492 | 1.065 | 1.0 | 1.129 | 0.097 | True |
| joint_noise_rad | 0.01 | A1 | 0.1 | 0.415 | 0.992 | 0.963 | 1.021 | 0.082 | True |
| joint_noise_rad | 0.01 | full_only | 1.0 | 0.492 | 1.065 | 1.004 | 1.136 | 0.097 | True |
| pos_noise_mm | 0.0 | A1 | 0.1 | 0.415 | 0.992 | 0.964 | 1.018 | 0.079 | True |
| pos_noise_mm | 0.0 | full_only | 1.0 | 0.489 | 1.057 | 1.008 | 1.115 | 0.095 | True |
| pos_noise_mm | 5.0 | A1 | 0.1 | 0.415 | 0.992 | 0.961 | 1.022 | 0.079 | True |
| pos_noise_mm | 5.0 | full_only | 1.0 | 0.499 | 1.08 | 1.022 | 1.141 | 0.097 | True |
| pos_noise_mm | 10.0 | A1 | 0.1 | 0.418 | 1.0 | 0.97 | 1.033 | 0.082 | True |
| pos_noise_mm | 10.0 | full_only | 1.0 | 0.494 | 1.068 | 1.004 | 1.136 | 0.097 | True |
| pos_noise_mm | 20.0 | A1 | 0.1 | 0.402 | 0.962 | 0.929 | 1.0 | 0.079 | True |
| pos_noise_mm | 20.0 | full_only | 1.0 | 0.448 | 0.97 | 0.892 | 1.043 | 0.077 | True |
| rot_noise_deg | 0.0 | A1 | 0.1 | 0.418 | 1.0 | 0.968 | 1.032 | 0.082 | True |
| rot_noise_deg | 0.0 | full_only | 1.0 | 0.494 | 1.068 | 1.007 | 1.135 | 0.097 | True |
| rot_noise_deg | 2.5 | A1 | 0.1 | 0.418 | 1.0 | 0.969 | 1.033 | 0.082 | True |
| rot_noise_deg | 2.5 | full_only | 1.0 | 0.494 | 1.068 | 1.004 | 1.129 | 0.097 | True |
| rot_noise_deg | 5.0 | A1 | 0.1 | 0.418 | 1.0 | 0.97 | 1.032 | 0.082 | True |
| rot_noise_deg | 5.0 | full_only | 1.0 | 0.494 | 1.068 | 1.008 | 1.141 | 0.097 | True |
| rot_noise_deg | 10.0 | A1 | 0.1 | 0.418 | 1.0 | 0.968 | 1.03 | 0.082 | True |
| rot_noise_deg | 10.0 | full_only | 1.0 | 0.494 | 1.068 | 1.004 | 1.135 | 0.097 | True |

Plot: `reports/e13/sweep_nan.png`

Every monitor and setting: `reports/e13/results.csv`.
