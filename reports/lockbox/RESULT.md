# Lockbox run: E1, E2, E17, E18

**Lockbox run** (opened once; `reports/lockbox/OPENED.json`).

Run 2026-11-30 11:11, commit `276d98eadcb144285d4812323e35e944b9059244` on `main`. Frozen models from `configs/frozen_model.json` (SHA-256 checked); rules R1 and R5 rebuilt from development data by the recipe R11 was frozen with (R11 rebuilt and checked equal to its frozen entry). Nothing fitted or thresholded here.

## E1. Real arm, unseen policies (headline)

Policies: grootn1.7, molmoact2. Check at 5 s, 10% false-alarm target. Attempts still running at 5 s.

| Monitor | Attempts | Detection (95% CI) | False alarms (95% CI) | ROC-AUC | Detection at the bar's 2.1% | Precision at 5% failures | Precision at 10% failures | Precision at 20% failures |
|---|---|---|---|---|---|---|---|---|
| M3_gbt_grip | 700 (546 failed) | 48.9% (44.8% to 53.1%) | 11.7% (6.7% to 17.4%) | 0.810 | 5.5% | 18% | 32% | 51% |
| R1 | 700 (546 failed) | 33.5% (29.7% to 37.4%) | 6.5% (2.7% to 10.5%) | 0.593 | 2.2% | 21% | 36% | 56% |

- **Paired difference, M3_gbt_grip - R1:** +15.4 points (+11.0 to +20.2), **M3_gbt_grip clearly beats R1**.
- ROC-AUC 0.810 vs 0.593 (DeLong p = 3.66e-14).
- Not reported: the plan's secondary panel at 2, 4, 6 and 8 s: the frozen model checks at 5 s only, so other times would need models that were never frozen.

Per policy (detection / false alarms):

| Policy | Monitor | Attempts | Detection | False alarms |
|---|---|---|---|---|
| grootn1.7 | M3_gbt_grip | 228 | 42.1% | 10.8% |
| grootn1.7 | R1 | 228 | 25.5% | 7.2% |
| molmoact2 | M3_gbt_grip | 472 | 51.4% | 12.7% |
| molmoact2 | R1 | 472 | 36.4% | 5.6% |

![E1](e1_curves.png)

Dots with shaded boxes: each monitor's operating point with its 95% box. R1's dot can sit off its curve: the curve pools all tasks, while R1 is given a threshold per task.

## E2 panel A. Simulator: unseen checkpoints 8 and 11 (headline)

Checkpoints [8, 11], check at 2.25 s, 5% false-alarm target. Never pooled with the other panel.

| Monitor | Attempts | Detection (95% CI) | False alarms (95% CI) | ROC-AUC | Detection at the bar's 2.1% | Precision at 5% failures | Precision at 10% failures | Precision at 20% failures |
|---|---|---|---|---|---|---|---|---|
| R11 (cheap, deployed) | 600 (374 failed) | 31.8% (26.9% to 36.4%) | 9.3% (5.8% to 13.2%) | 0.786 | 13.4% | 15% | 28% | 46% |
| M2_rf (full, deployed) | 600 (374 failed) | 45.7% (40.7% to 50.7%) | 8.4% (4.9% to 12.4%) | 0.864 | 19.8% | 22% | 38% | 58% |
| R5 (full, best rule) | 600 (374 failed) | 39.6% (34.6% to 44.1%) | 8.4% (4.9% to 12.3%) | 0.744 | 29.1% | 20% | 34% | 54% |

- **ML vs best rule, M2_rf - R5:** +6.1 points (+1.5 to +10.9), **M2_rf (full, deployed) clearly beats R5 (full, best rule)**. ROC-AUC difference +0.120 (DeLong p = 3.37e-11).
- Not reported: the cheap-sensor ML model and the adaptive monitor A5: the memo deploys R11 there and the chosen cheap ML model (M5_sequence) was not frozen (team decision, Nov 28); the chosen A5 budget was 0, i.e. cheap sensors only.

![E2 panel A](e2_panelA_curves.png)

## E2 panel B. Simulator: same checkpoints, held-out attempts (7, 9, 10, 12; secondary)

Checkpoints [7, 9, 10, 12], check at 2.25 s, 5% false-alarm target. Never pooled with the other panel.

| Monitor | Attempts | Detection (95% CI) | False alarms (95% CI) | ROC-AUC | Detection at the bar's 2.1% | Precision at 5% failures | Precision at 10% failures | Precision at 20% failures |
|---|---|---|---|---|---|---|---|---|
| R11 (cheap, deployed) | 239 (142 failed) | 37.3% (29.5% to 45.7%) | 4.1% (0.9% to 9.0%) | 0.806 | 12.0% | 32% | 50% | 69% |
| M2_rf (full, deployed) | 239 (142 failed) | 47.2% (39.1% to 55.8%) | 3.1% (0.0% to 7.3%) | 0.908 | 21.1% | 45% | 63% | 79% |
| R5 (full, best rule) | 239 (142 failed) | 37.3% (29.7% to 45.3%) | 3.1% (0.0% to 7.1%) | 0.756 | 23.2% | 39% | 57% | 75% |

- **ML vs best rule, M2_rf - R5:** +9.9 points (+0.0 to +18.6), **no clear difference**. ROC-AUC difference +0.152 (DeLong p = 3.64e-07).
- Not reported: the cheap-sensor ML model and the adaptive monitor A5: the memo deploys R11 there and the chosen cheap ML model (M5_sequence) was not frozen (team decision, Nov 28); the chosen A5 budget was 0, i.e. cheap sensors only.

![E2 panel B](e2_panelB_curves.png)

## E17. Share of the no-monitor cost removed (10 : 1 : 0.2)

| Monitor | 5% failures | 10% failures | 20% failures |
|---|---|---|---|
| M3_gbt_grip (real arm) | 27% | 38% | 44% |
| R1 (real arm) | 21% | 28% | 31% |
| R11 (cheap, deployed) (simulator panel A) | 14% | 23% | 28% |
| M2_rf (full, deployed) (simulator panel A) | -10% | 18% | 32% |
| R5 (full, best rule) (simulator panel A) | -16% | 12% | 26% |

Real arm, ranking at 5% failures and tracking 0.2, by missed-failure weight: 3: R1 > M3_gbt_grip; 5: R1 > M3_gbt_grip; 10: M3_gbt_grip > R1; 20: M3_gbt_grip > R1; 50: M3_gbt_grip > R1. **Robust over weights 5 to 20: no, the ranking flips.**

Simulator panel A, ranking at 5% failures and tracking 0.2, by missed-failure weight: 3: R11 (cheap, deployed) > M2_rf (full, deployed) > R5 (full, best rule); 5: R11 (cheap, deployed) > M2_rf (full, deployed) > R5 (full, best rule); 10: R11 (cheap, deployed) > M2_rf (full, deployed) > R5 (full, best rule); 20: R11 (cheap, deployed) > M2_rf (full, deployed) > R5 (full, best rule); 50: M2_rf (full, deployed) > R5 (full, best rule) > R11 (cheap, deployed). **Robust over weights 5 to 20: yes.**

## E18. Deployment bar (300 attempts/h, 5% failures, 8-h shift; pass: >= 12 resets prevented per shift and <= 6 false alarms per hour)

| Monitor | Saved share (E16) | Resets prevented per shift (95% CI) | False alarms per hour (95% CI) | Verdict |
|---|---|---|---|---|
| M3_gbt_grip | 1.00 | 58.6 (53.3 to 63.6) | 33.3 (20.3 to 48.1) | **fail** |
| R11 (simulator, panel A) | 0.93 | 35.7 (30.3 to 41.1) | 26.5 (16.4 to 37.8) | **fail** |
| M2_rf (simulator, panel A) | 0.95 | 52.2 (46.1 to 57.9) | 24.0 (13.9 to 34.0) | **fail** |

Saved shares: E16 M3_gbt_grip, all failures, abort 1.9 s: 0.998 (upper bound); E16 R11, all failures, abort 1.9 s: 0.934 (upper bound); E16 M2_rf, all failures, abort 1.9 s: 0.951 (upper bound).

![E18](e18_bar.png)

## Checksum convention (added Dec 4)
`OPENED.json`'s `results_sha256` is the SHA-256 of `results.json` as written at the opening on Windows, with CRLF line
endings (`591a95cd...`). Git stores the file with LF line endings, whose SHA-256 is `76691a8e...`. To check it from a
clone, hash the file with its line endings converted to CRLF; the content is otherwise identical.
