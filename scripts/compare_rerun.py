"""Compare an independent rerun (a fresh clone, rerun from the raw data) with the committed development results.

Checks the main development comparison behind the frozen choice: GBT + gripper features (task 07 --gripper) against
the best rule R1 at 5 s, unseen-robot folds. Tolerances, fixed before looking at the rerun:
    per-attempt scores       max absolute difference <= 1e-6 (same pinned packages and seeds, so expected identical)
    headline detection       within 0.5 percentage points
    python scripts/compare_rerun.py <rerun folder>     writes reports/reproduction/rerun_dec3.md
The lockbox is neither read nor rerun.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCORE_TOL, DET_TOL = 1e-6, 0.5


def scores(folder: Path, rel: str, t: int = 5) -> pd.Series:
    d = pd.read_csv(folder / rel)
    d = d[d.t == t]
    if "balance" in d:
        d = d[d.balance == "undersample"]
    return d.set_index("id").score.sort_index()


def headline(folder: Path) -> dict:
    c = pd.read_csv(folder / "reports/task07/grip/comparison_armnetbench.csv")
    ml = c[(c.t == 5) & c.chosen_balance].iloc[0]
    r = pd.read_csv(folder / "reports/rules/summary_armnetbench.csv")
    r1 = r[(r.variant == "main") & (r.rule == "R1") & (r.t == 5)].iloc[0]
    return {"GBT + gripper, failures caught at 10% false alarms": 100 * ml.detection_fa10,
            "GBT + gripper, false alarms": 100 * ml.false_alarm_rate,
            "GBT + gripper, ROC-AUC (x100)": 100 * ml.roc_auc,
            "Rule R1, failures caught": 100 * r1.test_detection,
            "Rule R1, false alarms": 100 * r1.test_false_alarms}


def main() -> None:
    rerun = Path(sys.argv[1]).resolve()
    commit = subprocess.run(["git", "-C", str(rerun), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    rows, ok = [], True
    for name, rel in (("GBT + gripper", "reports/task07/grip/armnetbench_M3_gbt_grip.csv"),
                      ("Rule R1", "reports/predictions/armnetbench_R1.csv")):
        a, b = scores(ROOT, rel), scores(rerun, rel)
        same_ids = a.index.equals(b.index)
        diff = float((a - b.reindex(a.index)).abs().max()) if same_ids else float("nan")
        good = same_ids and diff <= SCORE_TOL
        ok &= good
        rows.append(f"| {name}: per-attempt scores at 5 s | {len(a)} attempts | {len(b)} attempts | "
                    f"max difference {diff:.2e} | {'PASS' if good else 'FAIL'} |")
    h0, h1 = headline(ROOT), headline(rerun)
    for k in h0:
        good = abs(h0[k] - h1[k]) <= DET_TOL
        ok &= good
        rows.append(f"| {k} | {h0[k]:.1f} | {h1[k]:.1f} | {h1[k] - h0[k]:+.2f} | {'PASS' if good else 'FAIL'} |")
    lines = ["# Independent rerun of the main development comparison (Dec 3)", "",
             f"A fresh clone of commit `{commit}` in a separate folder, with its own Python environment (the clean-machine "
             "environment of Nov 29, installed from `requirements.txt`) and the raw data (downloaded by `scripts/download_data.py` "
             "on the Nov 29 clean machine and copied in). Every compared file was regenerated in the clone. "
             "Rerun from raw data: `scripts/clean_eda.py` -> `scripts/make_splits.py --check` -> `scripts/task03_rules.py` + "
             "`scripts/task03_rules_summary.py` and `scripts/task07_gbt.py --dataset armnetbench --gripper`. Compared with the committed files by "
             "`scripts/compare_rerun.py`. Tolerances fixed before the comparison: per-attempt scores within 1e-6, "
             "headline rates within 0.5 percentage points. The lockbox is neither read nor rerun; its numbers can be "
             "recomputed from `reports/lockbox/scores.csv`.", "",
             "| What | Committed | Rerun | Difference | Within tolerance |", "|---|---|---|---|---|", *rows, "",
             f"**Verdict: {'the rerun recovers the main comparison' if ok else 'NOT reproduced: see the rows marked FAIL'}.**"]
    out = ROOT / "reports/reproduction/rerun_dec3.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
