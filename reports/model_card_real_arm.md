# Model card: real-arm failure monitor (M3_gbt_grip)

The model the API serves for the real SO-101 arm. Chosen in the signed selection memo (`reports/selection_memo.md`),
frozen on Nov 28 (`configs/frozen_model.json`). Owner: Abdallah. Development results only; the lockbox (2 unseen
robot policies) is opened once on Dec 1 and its result is added below, whatever it is.

## What it does
- **Input:** the first 5 seconds (100 steps at 20 Hz) of one pick-and-place attempt: the 6 joint positions and
  the 6 joint commands of the arm. No camera, no object position, no task name.
- **Output:** a failure risk (0 to 1), an alarm (risk above 0.598), and a calibrated failure probability (Platt).
- **When:** one check, at 5 s into the attempt. Before 5 s, or for an attempt that has already ended, it says nothing.
- **Use it for:** an early warning that lets a person or a supervisor stop and retry an attempt that is likely to
  fail. Not for: safety stops, collision avoidance, or any decision without a person or a fallback.

## How it was built
| | |
|---|---|
| Algorithm | Gradient-boosted trees (LightGBM 4.5.0), 100 trees, 35 leaves, learning rate 0.010 (all settings in `configs/frozen_model.json`) |
| Features | 6 summaries (last, mean, std, min, max, change) of each of 18 channels (12 readings + 6 tracking errors = command minus position), plus 8 gripper features (E21); 116 in all |
| Training data | ArmNetBench SO-101 (real hardware recordings), development split only: 5 robot policies (ACT, Diffusion, pi0, pi0.5, SmolVLA), 1,345 attempts still running at 5 s, 985 of them failures |
| Class balance | undersampling, chosen on validation folds |
| Tuning | 30 Optuna trials, nested leave-one-policy-out: settings, threshold and calibrator chosen on policies held out of training |
| Threshold | 0.598, set for 10% false alarms on successes of policies the model had not seen |
| File | `models/final_armnetbench_cheap.joblib`, SHA-256 `3d58584b...6785e6`; the API refuses a file that does not match |
| Rebuild | `python scripts/freeze_gbt_grip.py` (called by `scripts/select_and_freeze.py --freeze`) |

## How well it works (development data, each robot scored while held out of training)
| | GBT + gripper | Best rule (R1, "gripper shut") | Chance |
|---|---|---|---|
| Failures caught at 5 s | **45.8%** | 40.2% | |
| False alarms (target 10%) | **13.3%** (10.0 to 16.9%) | 10.0% | |
| ROC-AUC | 0.75 | | 0.50 (shuffled labels: 95% below 0.53) |

- Against the best rule: +5.6 points [+1.8, +9.4], a clear gain, but partly because it alarms more often (13.3% vs 10%).
- Per robot (caught / false alarms): ACT 50% / 9%, Diffusion 67% / **32%**, pi0 44% / 10%, pi0.5 45% / 10%,
  SmolVLA 28% / 11%. It beats the rule on 4 of 5; on SmolVLA the rule catches more (55% vs 28%).
- The signals it relies on most (SHAP): the gripper's tracking error at the 5 s mark, how much the elbow command
  varies, the gripper's tracking error over the last second.
- Speed: about 3 ms per step through the API on a laptop (`reports/e2e/e2e_api_check.md`), 3.3 ms median in Docker (E14).

## Limits (read before using it)
- **About half of failures are still missed at 5 s.** It is an early warning, not a guarantee.
- **False alarms vary a lot between robots** (9% to 32%). On a new robot, check its false-alarm rate first.
- **A new robot costs part of the gain.** Within one robot ML's advantage over the rule is larger (E4: ROC-AUC
  gain +0.24 vs +0.17 on a new one), so re-tune on each new robot when possible. Resetting the threshold from only
  10 successful attempts was too noisy to help (E23).
- **It partly recognises which policy is running** from the first seconds (E6). This is one reason it does worse
  on robots it has not seen.
- **One arm type (SO-101), 8 tasks, 7 policies, one lab's recordings.** Untested on other arms, grippers, speeds or
  sensors. One task (Displayport) has no successes at all.
- **Optimistic development numbers.** The gripper features were designed after looking at development results; the
  lockbox is the honest test.
- **Early enough?** On the real arm 19 to 24 s remain after the alarm until the attempt ends (an upper bound, E16),
  so stopping in time is not the limit there; whether stopping is worth it depends on the cell (E3: when failures do
  no damage, a timeout can be enough).

## Responsible use
- Keep a person or a fallback in the loop: a missed alarm means the attempt simply runs as it would without the
  monitor, and a false alarm costs one retry.
- Report its false-alarm rate per robot, not only on average.
- Re-check it (and re-tune if possible) whenever the robot, policy, task or sensors change.

## Lockbox result (Dec 1)
*To be added after the one-time lockbox run (E1), unchanged whatever it shows.*
