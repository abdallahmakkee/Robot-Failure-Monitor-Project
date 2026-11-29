"""E25 (added Nov 29, after the doctor's question; exploratory, development data only): why does the real-arm
monitor (M3_gbt_grip, 5 s) raise 32% false alarms on Diffusion and catch only 28% of SmolVLA's failures, while it
works on ACT, pi0 and pi0.5?

Nothing is tuned and the lockbox is not read. Each robot is scored by the same held-out model as in task 07: trained on
the other 4 development policies with that fold's saved settings (reports/task07/grip/run_info_armnetbench.json), and
the rebuilt scores are checked against reports/task07/grip/armnetbench_M3_gbt_grip.csv. Then:
  1. Per robot and task: how well the scores separate failures from successes (ROC-AUC), and alarm rates.
  2. Which features move each robot's scores (LightGBM SHAP contributions of its held-out model), compared with the
     same outcome on the other robots.
  3. The raw values of those features, per robot and outcome.
    python scripts/e25_robot_gaps.py        writes reports/e25/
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
import task07_gbt as g7  # noqa: E402  (plugs GBT into task 02's fit)
from features.build import build_features  # noqa: E402

tb = g7.tb
OUT = ROOT / "reports" / "e25"
T, STEPS, BAL = 5, 100, "undersample"


def rebuild() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    meta, arrays, split, *_ = g7.load("armnetbench")
    X_all, mode = tb.features("armnetbench", "cheap", STEPS, arrays, meta.id)
    assert mode == "team"
    X_all = np.hstack([X_all, g7.gripper_features(STEPS, meta.id)])
    names = list(build_features("armnetbench", "cheap", STEPS).columns) + g7.GRIP_NAMES
    use = (split == "dev").to_numpy() & (meta[f"running_at_{T}s"].to_numpy() == 1) & np.isfinite(X_all).all(1)
    X, y, g = X_all[use], meta.y.to_numpy()[use], meta.group.to_numpy()[use]
    m = meta[use].reset_index(drop=True)
    info = json.loads((ROOT / "reports/task07/grip/run_info_armnetbench.json").read_text())
    folds = {f["test_group"]: f for f in info["folds"] if f["t"] == T and f["balance"] == BAL and f["tier"] == "cheap"}
    score, contrib, thr = np.full(len(y), np.nan), np.full(X.shape, np.nan), np.full(len(y), np.nan)
    for grp, f in folds.items():
        te = g == grp
        model = tb.fit("gbt", f["params"], X[~te], y[~te], BAL)
        score[te] = model.predict_proba(X[te])[:, 1]
        contrib[te] = model.predict(X[te], pred_contrib=True)[:, :-1]
        thr[te] = f["thresholds"]["fa10"]
    saved = pd.read_csv(ROOT / "reports/task07/grip/armnetbench_M3_gbt_grip.csv").query("t == @T")
    chk = m[["id"]].assign(score=score).merge(saved[["id", "score"]], on="id", suffixes=("", "_saved"))
    assert len(chk) == len(m) and np.allclose(chk.score, chk.score_saved, atol=1e-9), "rebuilt scores differ"
    d = m[["id", "group", "task_name" if "task_name" in m else "task", "y"]].copy()
    d.columns = ["id", "robot", "task", "failed"]
    d["score"], d["thr"] = score, thr
    d["alarm"] = d.score > d.thr
    return d, pd.DataFrame(contrib, columns=names), names


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d, C, names = rebuild()
    print("rebuilt held-out scores match the saved task 07 predictions")
    # 1. per robot and per robot x task
    rows = []
    groups = [((r, "ALL"), x) for r, x in d.groupby("robot")] + list(d.groupby(["robot", "task"]))
    for (r, t), x in groups:
        both = x.failed.nunique() == 2
        rows.append({"robot": r, "task": t, "n": len(x),
                     "failures": int(x.failed.sum()), "successes": int((1 - x.failed).sum()),
                     "auc": roc_auc_score(x.failed, x.score) if both else np.nan,
                     "caught%": 100 * x.alarm[x.failed == 1].mean(), "false_alarm%": 100 * x.alarm[x.failed == 0].mean(),
                     "median_score_success": x.score[x.failed == 0].median(),
                     "median_score_failure": x.score[x.failed == 1].median()})
    per = pd.DataFrame(rows).round(3)
    per.to_csv(OUT / "per_robot_task.csv", index=False)
    print(per.to_string())
    # 2. SHAP: which features move each robot's scores, versus the same outcome on the other robots
    C["robot"], C["failed"] = d.robot.to_numpy(), d.failed.to_numpy()
    out = []
    for r in sorted(d.robot.unique()):
        for outcome in (0, 1):
            mine = C[(C.robot == r) & (C.failed == outcome)][names].mean()
            rest = C[(C.robot != r) & (C.failed == outcome)][names].mean()
            out.append(pd.DataFrame({"robot": r, "outcome": "failure" if outcome else "success", "feature": names,
                                     "shap_mean": mine.values, "shap_mean_other_robots": rest.values,
                                     "difference": (mine - rest).values}))
    sh = pd.concat(out)
    sh.to_csv(OUT / "shap_by_robot.csv", index=False)
    for r, o in [("diffusion", "success"), ("smolvla", "failure")]:
        x = sh[(sh.robot == r) & (sh.outcome == o)].sort_values("difference", key=abs, ascending=False).head(8)
        print(f"\n{r} {o}es: features that move the score most compared with other robots' {o}es")
        print(x[["feature", "shap_mean", "shap_mean_other_robots", "difference"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
