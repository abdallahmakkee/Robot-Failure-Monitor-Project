"""Write examples/real_arm_cases.json: a few real-arm attempts a reviewer can run through the API without the dataset.

Added Nov 30, after the lockbox run. It does not re-run any experiment: the cases are lockbox attempts (policies the
frozen model never saw), and their expected answers are the scores already recorded by the one lockbox run
(reports/lockbox/scores.csv, R1's per-task thresholds from reports/lockbox/results.json).

Selection rule, fixed before looking at any case: for each of the 2 lockbox policies and each of the 4 outcomes of the
frozen model at 5 s (failure caught, failure missed, success with no alarm, success with a false alarm), the attempt
with the lowest episode number. So 8 cases, including the model's errors, not hand-picked good ones.

Each case stores the first 100 steps (5 s, 20 Hz) of the 12 readings the API takes per step (joint_pos0..5, then
joint_cmd0..5), the true outcome, and what the frozen model and the rule R1 said in the lockbox run. The script checks
that the API's frozen model gives the recorded risk for every case before writing.
    python scripts/make_reviewer_cases.py        needs the real-arm data (python scripts/download_data.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from dashboard import data as D  # noqa: E402
from serving.monitor import load_monitor  # noqa: E402
from task03_rules import thr_for  # noqa: E402

STEPS = 100
OUT = ROOT / "examples" / "real_arm_cases.json"
OUTCOMES = [("failed", True, "failure caught"), ("failed", False, "failure missed"),
            ("succeeded", False, "success, no alarm"), ("succeeded", True, "success, false alarm")]


def main() -> None:
    sc = pd.read_csv(ROOT / "reports/lockbox/scores.csv").query("experiment == 'E1'")
    sc["id"] = sc.id.astype(int)
    res = json.loads((ROOT / "reports/lockbox/results.json").read_text(encoding="utf-8"))
    r1_thr = {(None if k == "pooled" else k): v for k, v in res["rules"]["armnetbench/cheap"]["thresholds"].items()}
    sp = pd.read_csv(ROOT / "data/splits/armnetbench_splits.csv").set_index("episode_index")
    sc = sc.join(sp[["policy_type", "task"]], on="id")
    m = load_monitor("armnetbench")
    assert m.info.get("frozen"), "the API is not serving the frozen model"
    label = next(iter(m.check_steps))
    thr = m.thresholds[label]
    sc["ml_alarm"] = sc.M3_gbt_grip > thr
    sc["r1_thr"] = [float(thr_for(r1_thr, np.array([t]), "fa10")[0]) for t in sc.task]
    sc["r1_alarm"] = sc.R1 > sc.r1_thr
    cases = []
    for pol in sorted(sc.policy_type.unique()):
        for outcome, alarm, kind in OUTCOMES:
            pick = sc[(sc.policy_type == pol) & (sc.y == (outcome == "failed")) & (sc.ml_alarm == alarm)]
            if pick.empty:
                continue
            r = pick.sort_values("id").iloc[0]
            R = D.readings(int(r.id))[:STEPS]
            risk = m.check(R, label)["risk"]
            assert abs(risk - r.M3_gbt_grip) < 1e-9, f"episode {r.id}: API risk {risk} != lockbox {r.M3_gbt_grip}"
            cases.append({"case": f"{pol}: {kind}", "episode": int(r.id), "policy": pol, "task": r.task,
                          "true_outcome": outcome,
                          "expected": {"ml_risk": float(r.M3_gbt_grip), "ml_threshold": float(thr),
                                       "ml_alarm": bool(r.ml_alarm), "r1_score": float(r.R1),
                                       "r1_threshold": float(r.r1_thr), "r1_alarm": bool(r.r1_alarm)},
                          "readings": R.tolist()})
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "about": "Real-arm lockbox attempts (2 policies the frozen model never saw), first 5 s at 20 Hz. Expected "
                 "answers are from the one lockbox run (reports/lockbox/scores.csv). Selection: per policy and per "
                 "outcome of the model, the lowest episode number. Made by scripts/make_reviewer_cases.py; run them "
                 "with python scripts/try_one_case.py.",
        "inputs_per_step": [f"joint_pos{i}" for i in range(6)] + [f"joint_cmd{i}" for i in range(6)],
        "hz": 20, "cases": cases}, indent=1), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(cases)} cases, every API risk equals the lockbox record")
    for c in cases:
        e = c["expected"]
        print(f"  {c['case']:<38} ep {c['episode']:>5}  ML {e['ml_risk']:.3f} alarm {e['ml_alarm']!s:<5}  "
              f"R1 alarm {e['r1_alarm']}")


if __name__ == "__main__":
    main()
