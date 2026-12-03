"""E25 part 3 (added Dec 3, exploratory, development data only): the own-data fix with a threshold set on separate
attempts, so the test attempts are used for nothing but scoring.

Why: in part 2 (scripts/e25_own_data.py) the threshold for "failures caught at 10% false alarms" was set on the test
half's own successes, an "if the threshold were set right" number. A reviewer asked for the deployable version: freeze
the threshold before testing and report the remaining misses and false alarms.

For each robot (policy), its development attempts are split three ways, stratified by task x outcome, 10 times
(seeds 490..499):
    train 40%        added to the other 4 robots' attempts for training (setups below)
    calibration 30%  only to set the threshold: 10% false alarms on its successes
    test 30%         only to score: failures caught and false alarms, with that frozen threshold
Setups (same GBT settings as task 07's held-out fold for that robot, nothing tuned):
    other 4 robots only            a new robot; only its calibration attempts are used (to set the threshold)
    other 4 + 40% of this robot    the fix: some of the new robot's own labelled attempts in training
    rule R1                        the same calibration and test attempts, R1's saved development scores
The lockbox is not read.
    python scripts/e25_held_out_threshold.py      writes reports/e25/held_out_threshold.csv and RESULT_part3.md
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
T, STEPS, BAL, SEEDS, FA = 5, 100, "undersample", range(490, 500), 0.10
SHARES = (0.4, 0.3)          # train, calibration; the rest (30%) is the test part


def three_way(task, failed, rng):
    """Indices (train, calibration, test), stratified by task x outcome."""
    key = np.char.add(task.astype(str), failed.astype(str))
    tr, ca, te = [], [], []
    for k in np.unique(key):
        idx = rng.permutation(np.flatnonzero(key == k))
        a = int(round(len(idx) * SHARES[0]))
        b = a + int(round(len(idx) * SHARES[1]))
        tr += list(idx[:a]); ca += list(idx[a:b]); te += list(idx[b:])
    return np.array(tr, dtype=int), np.array(ca, dtype=int), np.array(te, dtype=int)


def frozen(cal_score, cal_y, test_score, test_y) -> dict:
    thr = float(np.quantile(cal_score[cal_y == 0], 1 - FA))
    a = test_score > thr
    return {"threshold": thr, "failures": int(test_y.sum()), "caught": int(a[test_y == 1].sum()),
            "successes": int((test_y == 0).sum()), "false_alarms": int(a[test_y == 0].sum()),
            "auc": float(roc_auc_score(test_y, test_score))}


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
            tr, ca, te = (mine[i] for i in three_way(task[mine], y[mine], np.random.default_rng(seed)))
            for name, train in {"other 4 robots only": others, "other 4 + 40% of this robot": np.r_[others, tr]}.items():
                m = tb.fit("gbt", params[robot], X[train], y[train], BAL)
                rows.append({"robot": robot, "seed": seed, "setup": name,
                             **frozen(m.predict_proba(X[ca])[:, 1], y[ca], m.predict_proba(X[te])[:, 1], y[te])})
            rows.append({"robot": robot, "seed": seed, "setup": "rule R1",
                         **frozen(r1.reindex(ids[ca]).to_numpy(), y[ca], r1.reindex(ids[te]).to_numpy(), y[te])})
        print(robot, "done", flush=True)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "held_out_threshold.csv", index=False, lineterminator="\n")

    order = ["other 4 robots only", "other 4 + 40% of this robot", "rule R1"]
    s = d.groupby(["robot", "setup"])[["failures", "caught", "successes", "false_alarms"]].sum()
    s["caught_pct"] = 100 * s.caught / s.failures
    s["fa_pct"] = 100 * s.false_alarms / s.successes
    spread = d.assign(c=100 * d.caught / d.failures).groupby(["robot", "setup"]).c.std()
    lines = ["# E25 part 3: the own-data fix with a frozen threshold (added Dec 3, exploratory)", "",
             "Development data only; the lockbox is not read. Script: `scripts/e25_held_out_threshold.py`. Each robot's "
             "attempts are split 40% train / 30% calibration / 30% test (stratified by task and outcome, 10 splits). The "
             "threshold is set on the calibration part's successes (10% false alarms) and frozen; the test part is used "
             "only to score. Counts are summed over the 10 test parts (each attempt appears in several of them).", "",
             "| Robot | Setup | Failures caught (test) | False alarms (test) | Spread of caught across splits |",
             "|---|---|---|---|---|"]
    for robot in sorted(d.robot.unique()):
        for st in order:
            r = s.loc[(robot, st)]
            lines.append(f"| {robot} | {st} | {int(r.caught)}/{int(r.failures)} ({r.caught_pct:.0f}%) | "
                         f"{int(r.false_alarms)}/{int(r.successes)} ({r.fa_pct:.0f}%) | ±{spread[(robot, st)]:.0f} points |")
    (OUT / "RESULT_part3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
