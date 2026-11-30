# Lockbox run: E1, E2, E17, E18

**DRY RUN on development data. These numbers are in-sample (the frozen models were trained on these attempts) and are NOT results.** They only show that the lockbox pipeline runs end to end. No lockbox attempt was selected or scored.

Run 2026-11-29 22:06, commit `2dc619d13944eac0ac32071e67f5feb848e75db9` on `main`. Frozen models from `configs/frozen_model.json` (SHA-256 checked); rules R1 and R5 rebuilt from development data by the recipe R11 was frozen with (R11 rebuilt and checked equal to its frozen entry). Nothing fitted or thresholded here.

## E1. Real arm, unseen policies (headline)

Policies: act, diffusion, pi0, pi0.5, smolvla. Check at 5 s, 10% false-alarm target. Attempts still running at 5 s.

| Monitor | Attempts | Detection (95% CI) | False alarms (95% CI) | ROC-AUC | Detection at the bar's 2.1% | Precision at 5% failures | Precision at 10% failures | Precision at 20% failures |
|---|---|---|---|---|---|---|---|---|
| M3_gbt_grip | 1345 (985 failed) | 67.9% (65.1% to 70.9%) | 0.6% (0.0% to 1.4%) | 0.966 | 32.6% | 87% | 93% | 97% |
| R1 | 1345 (985 failed) | 38.4% (35.4% to 41.5%) | 6.9% (4.5% to 9.5%) | 0.620 | 2.7% | 23% | 38% | 58% |

- **Paired difference, M3_gbt_grip - R1:** +29.5 points (+26.2 to +32.4), **M3_gbt_grip clearly beats R1**.
- ROC-AUC 0.966 vs 0.620 (DeLong p = 9.38e-102).
- Not reported: the plan's secondary panel at 2, 4, 6 and 8 s: the frozen model checks at 5 s only, so other times would need models that were never frozen.

Per policy (detection / false alarms):

| Policy | Monitor | Attempts | Detection | False alarms |
|---|---|---|---|---|
| act | M3_gbt_grip | 320 | 74.0% | 0.0% |
| act | R1 | 320 | 40.9% | 4.5% |
| diffusion | M3_gbt_grip | 237 | 71.7% | 0.0% |
| diffusion | R1 | 237 | 37.0% | 9.4% |
| pi0 | M3_gbt_grip | 234 | 56.5% | 1.1% |
| pi0 | R1 | 234 | 21.8% | 8.0% |
| pi0.5 | M3_gbt_grip | 235 | 47.6% | 0.0% |
| pi0.5 | R1 | 235 | 21.4% | 8.3% |
| smolvla | M3_gbt_grip | 319 | 75.2% | 2.2% |
| smolvla | R1 | 319 | 53.6% | 2.2% |

![E1](e1_curves.png)

Dots with shaded boxes: each monitor's operating point with its 95% box. R1's dot can sit off its curve: the curve pools all tasks, while R1 is given a threshold per task.

## E2 panel A. Simulator: dry-run stand-in, dev checkpoints (7, 9)

Checkpoints [7, 9], check at 2.25 s, 5% false-alarm target. Never pooled with the other panel.

| Monitor | Attempts | Detection (95% CI) | False alarms (95% CI) | ROC-AUC | Detection at the bar's 2.1% | Precision at 5% failures | Precision at 10% failures | Precision at 20% failures |
|---|---|---|---|---|---|---|---|---|
| R11 (cheap, deployed) | 480 (357 failed) | 27.5% (23.0% to 31.9%) | 7.3% (2.9% to 12.0%) | 0.778 | 9.2% | 16% | 29% | 48% |
| M2_rf (full, deployed) | 480 (357 failed) | 47.9% (42.9% to 52.9%) | 4.1% (0.9% to 7.8%) | 0.918 | 20.2% | 38% | 57% | 75% |
| R5 (full, best rule) | 480 (357 failed) | 33.6% (29.0% to 38.3%) | 8.1% (3.4% to 13.6%) | 0.661 | 24.1% | 18% | 31% | 51% |

- **ML vs best rule, M2_rf - R5:** +14.3 points (+9.5 to +19.0), **M2_rf (full, deployed) clearly beats R5 (full, best rule)**. ROC-AUC difference +0.257 (DeLong p = 4.72e-27).
- Not reported: the cheap-sensor ML model and the adaptive monitor A5: the memo deploys R11 there and the chosen cheap ML model (M5_sequence) was not frozen (team decision, Nov 28); the chosen A5 budget was 0, i.e. cheap sensors only.

![E2 panel A](e2_panelA_curves.png)

## E2 panel B. Simulator: dry-run stand-in, dev checkpoints (10, 12)

Checkpoints [10, 12], check at 2.25 s, 5% false-alarm target. Never pooled with the other panel.

| Monitor | Attempts | Detection (95% CI) | False alarms (95% CI) | ROC-AUC | Detection at the bar's 2.1% | Precision at 5% failures | Precision at 10% failures | Precision at 20% failures |
|---|---|---|---|---|---|---|---|---|
| R11 (cheap, deployed) | 480 (212 failed) | 41.0% (34.2% to 47.7%) | 3.7% (1.8% to 6.0%) | 0.843 | 17.0% | 37% | 55% | 73% |
| M2_rf (full, deployed) | 480 (212 failed) | 55.2% (48.4% to 61.5%) | 1.1% (0.0% to 2.6%) | 0.950 | 33.5% | 72% | 85% | 92% |
| R5 (full, best rule) | 480 (212 failed) | 44.3% (38.0% to 51.3%) | 3.4% (1.4% to 5.5%) | 0.803 | 32.1% | 41% | 59% | 77% |

- **ML vs best rule, M2_rf - R5:** +10.8 points (+5.6 to +16.2), **M2_rf (full, deployed) clearly beats R5 (full, best rule)**. ROC-AUC difference +0.147 (DeLong p = 5.52e-14).
- Not reported: the cheap-sensor ML model and the adaptive monitor A5: the memo deploys R11 there and the chosen cheap ML model (M5_sequence) was not frozen (team decision, Nov 28); the chosen A5 budget was 0, i.e. cheap sensors only.

![E2 panel B](e2_panelB_curves.png)

## E17. Share of the no-monitor cost removed (10 : 1 : 0.2)

| Monitor | 5% failures | 10% failures | 20% failures |
|---|---|---|---|
| M3_gbt_grip (real arm) | 67% | 67% | 68% |
| R1 (real arm) | 25% | 32% | 36% |
| R11 (cheap, deployed) (simulator panel A) | 14% | 21% | 25% |
| M2_rf (full, deployed) (simulator panel A) | 0% | 24% | 36% |
| R5 (full, best rule) (simulator panel A) | -22% | 6% | 20% |

Real arm, ranking at 5% failures and tracking 0.2, by missed-failure weight: 3: M3_gbt_grip > R1; 5: M3_gbt_grip > R1; 10: M3_gbt_grip > R1; 20: M3_gbt_grip > R1; 50: M3_gbt_grip > R1. **Robust over weights 5 to 20: yes.**

Simulator panel A, ranking at 5% failures and tracking 0.2, by missed-failure weight: 3: R11 (cheap, deployed) > M2_rf (full, deployed) > R5 (full, best rule); 5: R11 (cheap, deployed) > M2_rf (full, deployed) > R5 (full, best rule); 10: R11 (cheap, deployed) > M2_rf (full, deployed) > R5 (full, best rule); 20: M2_rf (full, deployed) > R11 (cheap, deployed) > R5 (full, best rule); 50: M2_rf (full, deployed) > R11 (cheap, deployed) > R5 (full, best rule). **Robust over weights 5 to 20: no, the ranking flips.**

## E18. Deployment bar (300 attempts/h, 5% failures, 8-h shift; pass: >= 12 resets prevented per shift and <= 6 false alarms per hour)

| Monitor | Saved share (E16) | Resets prevented per shift (95% CI) | False alarms per hour (95% CI) | Verdict |
|---|---|---|---|---|
| M3_gbt_grip | 1.00 | 81.3 (78.0 to 84.8) | 1.6 (0.0 to 4.0) | **clear pass** |
| R11 (simulator, panel A) | 0.92 | 30.4 (25.5 to 35.1) | 20.9 (9.3 to 34.8) | **fail** |
| M2_rf (simulator, panel A) | 0.95 | 54.4 (48.4 to 60.5) | 11.6 (2.3 to 20.9) | **fail** |

Saved shares: E16 M3_gbt_grip, all failures, abort 2.1 s: 0.998 (upper bound); E16 R11, all failures, abort 2.1 s: 0.924 (upper bound); E16 M2_rf, all failures, abort 2.1 s: 0.947 (upper bound).

![E18](e18_bar.png)

