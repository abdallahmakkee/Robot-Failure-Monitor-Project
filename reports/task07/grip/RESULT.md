# E21 result: gripper features (real arm, Nov 26, development data only)

Pre-registered in experiments/analysis_plan.md (E21) before running. Same GBT, 30 Optuna trials, folds, thresholds
and calibration as M3_gbt; only 8 gripper features (joint 5) are added to the shared ones.

**Verdict: clear gain at the headline time; candidate for the selection memo** (lockbox tests it once, Dec 1).

| time | M3_gbt detection @10% FA | M3_gbt_grip | paired difference [95% CI] |
|---|---|---|---|
| 2 s | 17.4% | 19.5% | +2.1 [0.0, +4.3] no clear difference |
| 4 s | 23.9% | 28.4% | +4.6 [+1.8, +7.3] beats |
| **5 s** | **38.7%** | **45.8%** | **+7.1 [+4.4, +9.6] clearly beats** |
| 6 s | 44.6% | 46.2% | +1.6 [-1.1, +4.3] no clear difference |
| 8 s | 35.6% | 37.4% | +1.7 [-0.5, +4.2] no clear difference |

- At 5 s M3_gbt_grip also clearly beats LR (+9.0 [+5.8, +12.4]) and RF (+11.2 [+8.2, +13.9]).
- Per held-out policy at 5 s, detection and false alarms are more even: pi0 30% -> 44%, pi0.5 21% -> 45%,
  SmolVLA 19% -> 28%; false alarms 9-11% for four policies (were 1-11%); Diffusion 38% -> 32%.
- Caveat: two improvements were tried on development data (E20 failed, E21 worked), so the development gain may be
  a little optimistic. The lockbox (2 unseen policies, opened once) is the honest test.

Prediction file kept in this folder until the selection memo decides. Tables: comparison_armnetbench.md.
