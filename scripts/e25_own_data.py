"""E25 part 2 (added Nov 29, exploratory, development data only): how much does adding some of a new robot's own
attempts help the real-arm monitor (GBT + gripper, 5 s)?

For each robot (policy): its development attempts are split in half, stratified by task and outcome, 10 times (seeds
490..499). The test half is never trained on. Training sets, all scored on the same test half:
    other 4 robots only            (as in task 07: a new, unseen robot)
    other 4 + 25% of this robot    (half of the training half)
    other 4 + 50% of this robot    (the whole training half)
    this robot's 50% only          (like E4: own data, no other robots)
Same GBT settings as task 07's held-out fold for that robot (reports/task07/grip/run_info_armnetbench.json): nothing is
tuned, so "own data only" cannot train when the fold's min_child_samples is larger than that robot's half allows
(pi0: 49, SmolVLA: 27 with 22 successes); those runs give one score for every attempt and are reported as missing
(constant_model = True), not as 0. Measures: ROC-AUC (no threshold needed) and failures caught when the threshold gives 10% false alarms on the
test half's successes (an "if the threshold were set right" number, the same for every setup and for the rule R1).
The lockbox is not read.
    python scripts/e25_own_data.py          writes reports/e25/own_data.csv and own_data_summary.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import task07_gbt as g7  # noqa: E402

tb = g7.tb
OUT = ROOT / "reports" / "e25"
T, STEPS, BAL, SEEDS = 5, 100, "undersample", range(490, 500)


def caught_at_10(score, failed) -> float:
    thr = np.quantile(score[failed == 0], 0.90)
    return float((score[failed == 1] > thr).mean())


def half_split(task, failed, rng) -> tuple[np.ndarray, np.ndarray]:
    """Indices: (training half in random order, test half), stratified by task x outcome."""
    tr, te = [], []
    for key in np.unique(np.char.add(task.astype(str), failed.astype(str))):
        idx = rng.permutation(np.flatnonzero(np.char.add(task.astype(str), failed.astype(str)) == key))
        k = len(idx) // 2
        tr += list(idx[:k]); te += list(idx[k:])
    return rng.permutation(np.array(tr, dtype=int)), np.array(te, dtype=int)


def main() -> None:
    meta, arrays, split, *_ = g7.load("armnetbench")
    X_all, mode = tb.features("armnetbench", "cheap", STEPS, arrays, meta.id)
    assert mode == "team"
    X_all = np.hstack([X_all, g7.gripper_features(STEPS, meta.id)])
    use = (split == "dev").to_numpy() & (meta[f"running_at_{T}s"].to_numpy() == 1) & np.isfinite(X_all).all(1)
    X, y, g = X_all[use], meta.y.to_numpy()[use], meta.group.to_numpy()[use]
    task, ids = meta.task.to_numpy()[use], meta.id.to_numpy()[use]
    r1 = pd.read_csv(ROOT / "reports/predictions/armnetbench_R1.csv").query("t == @T").set_index("id").score
    info = json.loads((ROOT / "reports/task07/grip/run_info_armnetbench.json").read_text())
    params = {f["test_group"]: f["params"] for f in info["folds"] if f["t"] == T and f["balance"] == BAL}
    rows = []
    for robot in sorted(np.unique(g)):
        mine, others = np.flatnonzero(g == robot), np.flatnonzero(g != robot)
        for seed in SEEDS:
            tr, te = half_split(task[mine], y[mine], np.random.default_rng(seed))
            tr, te = mine[tr], mine[te]
            quarter = tr[: len(tr) // 2]
            setups = {"other 4 robots only": others, "other 4 + 25% of this robot": np.r_[others, quarter],
                      "other 4 + 50% of this robot": np.r_[others, tr], "this robot's 50% only": tr}
            for name, train in setups.items():
                s = tb.fit("gbt", params[robot], X[train], y[train], BAL).predict_proba(X[te])[:, 1]
                flat = np.ptp(s) == 0          # no split possible: the fold's min_child_samples exceeds the data
                rows.append({"robot": robot, "seed": seed, "setup": name, "n_test": len(te), "constant_model": flat,
                             "auc": np.nan if flat else roc_auc_score(y[te], s),
                             "caught_at_10fa": np.nan if flat else caught_at_10(s, y[te])})
            rs = r1.reindex(ids[te]).to_numpy()
            rows.append({"robot": robot, "seed": seed, "setup": "rule R1", "n_test": len(te),
                         "auc": roc_auc_score(y[te], rs), "caught_at_10fa": caught_at_10(rs, y[te])})
        print(robot, "done", flush=True)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "own_data.csv", index=False)
    order = ["other 4 robots only", "other 4 + 25% of this robot", "other 4 + 50% of this robot",
             "this robot's 50% only", "rule R1"]
    summ = d.groupby(["robot", "setup"])[["auc", "caught_at_10fa"]].agg(["mean", "std"]).round(3)
    summ.to_csv(OUT / "own_data_summary.csv")
    auc = d.pivot_table(index="robot", columns="setup", values="auc")[order]
    cau = d.pivot_table(index="robot", columns="setup", values="caught_at_10fa")[order]
    print("\nROC-AUC (mean of 10 splits)\n", auc.round(2).to_string())
    print("\nFailures caught at 10% false alarms (mean of 10 splits)\n", (100 * cau).round(0).to_string())


if __name__ == "__main__":
    main()
