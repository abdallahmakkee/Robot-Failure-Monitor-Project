# E20 result: per-policy normalisation (Nov 26, development data only)

Pre-registered in experiments/analysis_plan.md (E20) before running. Same GBT, 30 Optuna trials, folds, thresholds
and calibration as M3_gbt; only the features are rescaled within each policy (median / IQR, no labels).

**Verdict: no gain, keep M3_gbt** (the outcome fixed in advance for "includes 0 or below").

- Real arm, 5 s, 10% false alarms: 36.3% vs 38.7% detection, paired difference -2.3 points [-5.9, +1.4],
  no clear difference. Worse at 4, 6 and 8 s; better only at 2 s (+5.7 [+2.6, +8.8]).
- Simulator: worse at every time and tier except cheap 2.25 s (no difference), e.g. full 2.25 s -23 points.
- Per held-out policy at 5 s it moved detection between policies rather than evening it out
  (SmolVLA 19% -> 53% but false alarms 7% -> 33%; ACT 52% -> 28%; Diffusion false alarms stayed at 38%).
- Likely reason: absolute values carry information the rescaling removes (in simulation the can height;
  on the real arm the policy's own scale of tracking error).

Prediction files are kept here (not in reports/predictions/) so the combined table and the selection memo
only see M3_gbt. Tables: comparison_*.md in this folder.
