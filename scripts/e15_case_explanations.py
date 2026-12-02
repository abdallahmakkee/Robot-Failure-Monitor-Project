"""E15 case studies: the sensors behind each case-study alarm (README sections 7 and 8, the explanation TODO).

For each of the 10 case-study attempts in reports/e15/cases.csv (5 most confident missed failures, 5 most confident
false alarms of the random forest with full sensors at 2.25 s), this script rebuilds the exact held-out model that scored
it and splits its risk into per-feature contributions.

How the model is rebuilt (nothing is re-tuned, the lockbox is not read):
    * Same rows as task 02: development attempts still running at step 45, team features (features/build.py, full tier).
    * Same fold: trained on every development checkpoint except the attempt's own (leave one checkpoint out).
    * Same settings: the tuned parameters saved for that fold in reports/task02/run_info_robomimic.json, the chosen
      class balance (undersample) and the same seed, through task02_baselines.fit.
    * Check: the rebuilt model must give the score saved in cases.csv (to within 1e-6), otherwise the script stops.

How the risk is split: path contributions of the forest (the Saabas / "treeinterpreter" method). In each tree, the
failure share changes at every split on the way from the root to the leaf; that change is credited to the feature
used at the split. Averaged over trees, base rate + sum of contributions = the model's score exactly (checked).
This is the random-forest counterpart of the SHAP values the dashboard gets from LightGBM; it needs no extra package.
Contributions are in score units (failure probability of the undersampled forest, before calibration):
positive pushes towards "failure", negative towards "success".

Writes reports/e15/:
    case_explanations.csv   every feature's contribution for every case (long format)
    case_explanations.md    per case: top 5 features up and down, and a per-sensor summary

Usage (project folder, virtual environment active):
    python scripts/e15_case_explanations.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import task02_baselines as tb  # noqa: E402
from features.build import build_features  # noqa: E402

DATASET, TIER, MODEL = "robomimic", "full", "rf"
STEP = tb.HEADLINE[DATASET]                      # 45 steps = 2.25 s
OUT = ROOT / "reports" / "e15"
CASES = OUT / "cases.csv"
RUN_INFO = ROOT / "reports" / "task02" / f"run_info_{DATASET}.json"

STAT_WORDS = {"last": "value at 2.25 s", "mean": "average", "std": "variation", "min": "lowest",
              "max": "highest", "change": "change since start"}
AXES = "xyz"


def sensor_words(ch: str) -> str:
    """A channel name in words, e.g. 'can_pos2' -> 'can height'."""
    i = int(ch[-1]) if ch[-1].isdigit() else None
    base = ch.rstrip("0123456789")
    if base == "eef_pos":
        return "hand height" if i == 2 else f"hand position {AXES[i]}"
    if base == "gripper_qpos":
        return f"gripper finger {i + 1} opening"
    if base == "joint_pos":
        return f"joint {i + 1} angle"
    if base == "joint_vel":
        return f"joint {i + 1} speed"
    if base == "action":
        if i < 3:
            return f"commanded hand move {AXES[i]}"
        if i < 6:
            return f"commanded hand turn {AXES[i - 3]}"
        return "gripper open/close command"
    if base == "can_pos":
        return "can height" if i == 2 else f"can position {AXES[i]}"
    if base == "can_to_eef":
        return f"can-to-hand offset {AXES[i]}"
    if ch == "can_to_eef_dist":
        return "can-to-hand distance"
    return ch


def sensor_group(ch: str) -> str:
    """Coarse group used for the per-sensor summary."""
    if ch.startswith(("can_pos", "can_to_eef")):
        return "camera: can position / can-to-hand"
    if ch.startswith("gripper_qpos") or ch == "action6":
        return "gripper (fingers and command)"
    if ch.startswith("eef_pos"):
        return "hand position"
    if ch.startswith("action"):
        return "commanded hand motion"
    return "arm joints (angles and speeds)"


def words(feature: str) -> str:
    ch, st = feature.split("__")
    return f"{sensor_words(ch)}: {STAT_WORDS[st]}"


def path_contributions(rf, x: np.ndarray) -> tuple[float, np.ndarray]:
    """Base rate and per-feature contributions to rf.predict_proba(x)[failure], averaged over trees."""
    pos = list(rf.classes_).index(1)
    bias, contrib = 0.0, np.zeros(len(x))
    for est in rf.estimators_:
        t = est.tree_
        v = t.value[:, 0, :]
        v = v[:, pos] / v.sum(1)                        # failure share at each node (counts or fractions)
        nodes = est.decision_path(x[None]).indices      # root -> leaf, node ids increase along a path
        nodes = np.sort(nodes)
        bias += v[nodes[0]]
        for parent, child in zip(nodes[:-1], nodes[1:]):
            contrib[t.feature[parent]] += v[child] - v[parent]
    n = len(rf.estimators_)
    return bias / n, contrib / n


def main() -> None:
    cases = pd.read_csv(CASES)
    info = json.loads(RUN_INFO.read_text())
    balance = info["chosen_balance"][f"{TIER}/{MODEL}"]
    params = {f["test_group"]: f["params"] for f in info["folds"]
              if f["tier"] == TIER and f["t"] == STEP and f["model"] == MODEL and f["balance"] == balance}

    meta, _ = tb.load_can()
    split, _ = tb.can_splits(meta)
    df = build_features(dataset=DATASET, tier=TIER, prefix_steps=STEP)
    names = list(df.columns)
    X_all = df.reindex(meta.id.to_numpy()).to_numpy(dtype=float)
    eligible = meta[f"done_by_step_{STEP}"].to_numpy() == 0
    use = (split == "dev").to_numpy() & eligible & np.isfinite(X_all).all(1)
    assert not meta.checkpoint[use].isin(tb.CAN_LOCKBOX).any(), "lockbox checkpoint in development data"
    X, y = X_all[use], meta.y.to_numpy()[use]
    g, ids = meta.group.to_numpy()[use], meta.id.to_numpy()[use]
    row_of = {d: i for i, d in enumerate(ids)}

    models, rows, md = {}, [], []
    for _, c in cases.iterrows():
        fold = str(int(c.checkpoint))
        if fold not in models:
            tr = g.astype(str) != fold
            models[fold] = tb.fit(MODEL, params[fold], X[tr], y[tr], balance)
            print(f"fold {fold}: refit on {tr.sum()} attempts, params {params[fold]}")
        rf = models[fold]
        x = X[row_of[c.id]]
        score = rf.predict_proba(x[None])[0, list(rf.classes_).index(1)]
        if abs(score - c.score) > 1e-6:
            raise SystemExit(f"{c.id}: rebuilt score {score:.6f} != saved {c.score:.6f}; model not reproduced")
        bias, contrib = path_contributions(rf, x)
        assert abs(bias + contrib.sum() - score) < 1e-9, "contributions do not add up to the score"
        for f, v, val in zip(names, contrib, x):
            rows.append({"case": c.case, "id": c.id, "checkpoint": int(c.checkpoint), "ftype": c.ftype,
                         "score": score, "base": bias, "feature": f, "sensor": sensor_group(f.split("__")[0]),
                         "words": words(f), "value": val, "contribution": v})
        print(f"{c.id}: score {score:.3f} = base {bias:.3f} + contributions {contrib.sum():+.3f}")

    long = pd.DataFrame(rows)
    long.to_csv(OUT / "case_explanations.csv", index=False, lineterminator="\n")

    md += ["# E15 case studies: the sensors behind each alarm", "",
           f"Random forest, full sensors, 2.25 s (step {STEP}), each case scored by its own held-out fold model "
           "(rebuilt from task 02's saved settings; every rebuilt score matches `cases.csv`). Contributions are path "
           "contributions of the forest: base rate + contributions = score. Positive = pushed towards failure. "
           "Threshold for 5% false alarms is about 0.78-0.80 depending on the fold.", "",
           "Failure types come from the automatic can-height rule. The task 06 replay check (set up by Rasha, 30 clips "
           "watched blind by Christia) agreed on only 22 of 30 and confirmed only 4 of 10 automatic \"lifted then "
           "dropped\" as real drops (`reports/task06/label_check.md`). None of the 5 missed failures below was in the "
           "watched sample, so \"lifted then dropped\" is an unverified automatic label: they are confident misses, "
           "not confirmed drops. The sensor contributions come from recorded states and do not depend on the label.", ""]
    md += ["## Per-sensor summary (sum of contributions)", "",
           "| case | id | score | " + " | ".join(sorted(long.sensor.unique())) + " |",
           "|---|---|---|" + "---|" * long.sensor.nunique()]
    for (case, d), s in long.groupby(["case", "id"], sort=False):
        by = s.groupby("sensor").contribution.sum()
        md.append(f"| {case} | {d} | {s.score.iloc[0]:.2f} | "
                  + " | ".join(f"{by[k]:+.2f}" for k in sorted(long.sensor.unique())) + " |")
    md.append("")
    for (case, d), s in long.groupby(["case", "id"], sort=False):
        s = s.sort_values("contribution")
        md += [f"## {d} ({case}, checkpoint {s.checkpoint.iloc[0]}, {s.ftype.iloc[0]})", "",
               f"Score {s.score.iloc[0]:.3f} = base {s.base.iloc[0]:.3f} + contributions "
               f"{s.contribution.sum():+.3f}.", "", "| towards failure | push | towards success | push |",
               "|---|---|---|---|"]
        up, down = s.iloc[::-1].head(5), s.head(5)
        for (_, a), (_, b) in zip(up.iterrows(), down.iterrows()):
            md.append(f"| {a.words} ({a.value:.3g}) | {a.contribution:+.3f} | {b.words} ({b.value:.3g}) | "
                      f"{b.contribution:+.3f} |")
        md.append("")
    (OUT / "case_explanations.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'case_explanations.md'} and case_explanations.csv")


if __name__ == "__main__":
    main()
