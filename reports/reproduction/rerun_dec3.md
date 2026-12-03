# Independent rerun of the main development comparison (Dec 3)

A fresh clone of commit `1f4a818` in a separate folder, with its own Python environment (the clean-machine environment of Nov 29, installed from `requirements.txt`) and the raw data (downloaded by `scripts/download_data.py` on the Nov 29 clean machine and copied in). Every compared file was regenerated in the clone. Rerun from raw data: `scripts/clean_eda.py` -> `scripts/make_splits.py --check` -> `scripts/task03_rules.py` + `scripts/task03_rules_summary.py` and `scripts/task07_gbt.py --dataset armnetbench --gripper`. Compared with the committed files by `scripts/compare_rerun.py`. Tolerances fixed before the comparison: per-attempt scores within 1e-6, headline rates within 0.5 percentage points. The lockbox is neither read nor rerun; its numbers can be recomputed from `reports/lockbox/scores.csv`.

| What | Committed | Rerun | Difference | Within tolerance |
|---|---|---|---|---|
| GBT + gripper: per-attempt scores at 5 s | 1345 attempts | 1345 attempts | max difference 0.00e+00 | PASS |
| Rule R1: per-attempt scores at 5 s | 1345 attempts | 1345 attempts | max difference 0.00e+00 | PASS |
| GBT + gripper, failures caught at 10% false alarms | 45.8 | 45.8 | +0.00 | PASS |
| GBT + gripper, false alarms | 13.3 | 13.3 | +0.00 | PASS |
| GBT + gripper, ROC-AUC (x100) | 75.3 | 75.3 | +0.00 | PASS |
| Rule R1, failures caught | 40.2 | 40.2 | +0.00 | PASS |
| Rule R1, false alarms | 10.0 | 10.0 | +0.00 | PASS |

**Verdict: the rerun recovers the main comparison.**
