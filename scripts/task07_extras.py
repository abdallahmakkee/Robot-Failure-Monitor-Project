"""E22 and E23 (analysis plan): two add-ons built from saved predictions only, real arm, development data.

E22  majority vote: alarm if at least 2 of LR, RF and GBT+gripper alarm, each at its own validation threshold.
E23  ten-attempt setup: reset each new robot's threshold from 10 of its own successful attempts.

No model is refitted. Inputs: reports/predictions/armnetbench_M1_logreg.csv and _M2_rf.csv (chosen balance from
reports/task02/run_info_armnetbench.json) and reports/task07/grip/armnetbench_M3_gbt_grip.csv.
Writes reports/task07/extras/E22_vote.csv, E23_setup.csv and RESULT.md.

Usage: python scripts/task07_extras.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import task02_baselines as tb  # noqa: E402

OUT = ROOT / "reports" / "task07" / "extras"
KEY = "thr_fa10"            # real-arm operating point: 10% false alarms
HEAD = 5                    # seconds
N_SETUP, N_DRAWS = 10, 50


def load() -> pd.DataFrame:
    """One row per (id, t) with each model's score and threshold."""
    bal = json.loads((tb.OUT / "run_info_armnetbench.json").read_text())["chosen_balance"]
    parts = []
    for name, f, short in (("lr", tb.PRED_DIR / "armnetbench_M1_logreg.csv", "logreg"),
                           ("rf", tb.PRED_DIR / "armnetbench_M2_rf.csv", "rf"),
                           ("gbt", ROOT / "reports/task07/grip/armnetbench_M3_gbt_grip.csv", None)):
        d = pd.read_csv(f)
        if short:
            d = d[d.balance == bal[f"cheap/{short}"]]
        parts.append(d[["id", "t", "fold", "y", "score", KEY]].rename(columns={"score": f"s_{name}", KEY: f"thr_{name}"}))
    df = parts[0]
    for p in parts[1:]:
        df = df.merge(p, on=["id", "t", "fold", "y"], how="inner")
    return df


def rates(alarm: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    return float(alarm[y == 1].mean()), float(alarm[y == 0].mean())


def e22(df: pd.DataFrame) -> pd.DataFrame:
    rng, rows = np.random.default_rng(tb.SEED), []
    for t, d in df.groupby("t"):
        y = d.y.to_numpy()
        al = {m: (d[f"s_{m}"] > d[f"thr_{m}"]).to_numpy() for m in ("lr", "rf", "gbt")}
        vote = (al["lr"].astype(int) + al["rf"] + al["gbt"]) >= 2
        det_v, fa_v = rates(vote, y)
        det_g, fa_g = rates(al["gbt"], y)
        pos = np.flatnonzero(y == 1)
        diffs = [vote[i].mean() - al["gbt"][i].mean() for i in
                 (rng.choice(pos, len(pos)) for _ in range(tb.N_BOOT))]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"t": t, "n": len(y), "vote_detection": det_v, "vote_false_alarms": fa_v,
                     "gbt_grip_detection": det_g, "gbt_grip_false_alarms": fa_g,
                     "detection_difference": det_v - det_g, "diff_ci_low": lo, "diff_ci_high": hi})
    return pd.DataFrame(rows)


def e23(df: pd.DataFrame) -> pd.DataFrame:
    rng, rows = np.random.default_rng(tb.SEED), []
    for (t, pol), d in df.groupby(["t", "fold"]):
        y, s, thr = d.y.to_numpy(), d.s_gbt.to_numpy(), d.thr_gbt.to_numpy()
        succ = np.flatnonzero(y == 0)
        if len(succ) <= N_SETUP:
            continue
        res = []
        for _ in range(N_DRAWS):
            setup = rng.choice(succ, N_SETUP, replace=False)
            rest = np.setdiff1d(np.arange(len(y)), setup)
            new_thr = np.quantile(s[setup], 0.9)
            res.append(rates(s[rest] > new_thr, y[rest]) + rates(s[rest] > thr[rest], y[rest]))
        r = np.array(res)
        rows.append({"t": t, "policy": pol, "setup_detection": r[:, 0].mean(), "setup_false_alarms": r[:, 1].mean(),
                     "setup_fa_p10": np.percentile(r[:, 1], 10), "setup_fa_p90": np.percentile(r[:, 1], 90),
                     "training_thr_detection": r[:, 2].mean(), "training_thr_false_alarms": r[:, 3].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    df = load()
    OUT.mkdir(parents=True, exist_ok=True)
    v, s = e22(df), e23(df)
    v.to_csv(OUT / "E22_vote.csv", index=False)
    s.to_csv(OUT / "E23_setup.csv", index=False)
    pooled = (s.groupby("t")[["setup_detection", "setup_false_alarms", "training_thr_detection",
                              "training_thr_false_alarms"]].mean().reset_index())
    (OUT / "RESULT.md").write_text(
        "# E22 and E23 (real arm, development data, from saved predictions)\n\n"
        "## E22: majority vote (2 of LR, RF, GBT+gripper) vs GBT+gripper alone, 10% false-alarm thresholds\n\n"
        + tb.md_table(v.round(3)) + "\n\n## E23: threshold reset from 10 successful attempts of each new robot "
        f"({N_DRAWS} random draws), per held-out policy\n\n" + tb.md_table(s.round(3))
        + "\n\nMean over the 5 policies:\n\n" + tb.md_table(pooled.round(3)) + "\n", encoding="utf-8")
    print(v.round(3).to_string(index=False))
    print(s[s.t == HEAD].round(3).to_string(index=False))
    print(pooled.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
