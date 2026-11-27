"""Task 03 (Rasha): run every non-ML rule on the development data, tuned on training folds only.

Protocol (experiments/analysis_plan.md, shared definitions and E11, E19), the same as the ML models:
    - development attempts only (split == "dev"); the lockbox is never read;
    - Can: steps 15, 30, 45, 60, attempts that already succeeded are dropped (same rows as task 02);
      real arm: 2, 4, 5, 6, 8 s, attempts that already ended are dropped (same rows as task 02);
    - test fold = one held-out checkpoint (Can) or policy (real arm), i.e. fold_unseen;
    - inside the training folds, leave one more group out: every setting of the rule is fitted on the rest and
      scored on the left-out group. The setting with the best validation detection at the primary false-alarm
      rate (Can 5%, real arm 10%) is kept, and the thresholds come from those validation scores only;
    - the rule is then refitted on all training folds with that setting and scores the test fold once.

Real arm, three versions of every rule:
    main         per-task thresholds (the plan: rules are given the task), fold_unseen   -> reports/predictions/
    notask       one pooled threshold, fold_unseen (E11: how much the task helps rules)  -> reports/predictions/rule_variants/
    unseen_task  one pooled threshold, fold_task (E19, leave one task out)               -> reports/predictions/rule_variants/
Only the main version sits in reports/predictions/, so the comparison scripts pick the best rule from rules that
were given the task, as the plan requires.

Usage (project folder, virtual environment active):
    python scripts/task03_rules.py                         both datasets, every rule (about 15 minutes)
    python scripts/task03_rules.py --dataset robomimic --rules R2 T1 --times 45
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features import build, predictions  # noqa: E402
from models.rules import RULES, Prefix, dtw_matrix, gripper_gap, threshold_at  # noqa: E402

CFG = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))
CELL = CFG["reference_cell"]
BAR_FA = CFG["deployment_bar"]["max_false_alarms_per_hour"] / (CELL["attempts_per_hour"] * (1 - CELL["failure_rate"]))
OPS = CFG["primary_operating_points"]
PRIMARY_FA = {"robomimic": OPS["simulation_can"]["false_alarm_rate"], "armnetbench": OPS["real_arm"]["false_alarm_rate"]}
FA_TARGETS = {f"fa{int(round(f * 100)):02d}": f for f in OPS["secondary_false_alarm_rates"]}
FA_TARGETS["bar"] = BAR_FA
TIMES = {"robomimic": [15, 30, 45, 60], "armnetbench": [2, 4, 5, 6, 8]}
HZ = 20
MIN_TASK_SUCCESSES = 10          # a per-task threshold needs at least this many validation successes in the task
OUT = ROOT / "reports" / "rules"
VARIANT_DIR = predictions.PRED_DIR / "rule_variants"
VARIANTS = {"robomimic": [("main", "fold_unseen", False)],
            "armnetbench": [("main", "fold_unseen", True), ("notask", "fold_unseen", False),
                            ("unseen_task", "fold_task", False)]}


# ================================================================ data
def dev_prefix(dataset: str, tier: str, t: int) -> tuple[Prefix, np.ndarray, pd.DataFrame]:
    """Development attempts still running at t, their prefix, labels (1 = failure) and fold columns."""
    if dataset == "robomimic":
        sp = pd.read_csv(ROOT / "data" / "splits" / "robomimic_splits.csv").set_index("demo")
        meta = pd.read_csv(ROOT / "data" / "processed" / "robomimic_attempts_clean.csv").set_index("demo")
        ids, X, ch = build.load_prefix(dataset, tier, t)
        keep = (sp.loc[ids, "split"].to_numpy() == "dev") & (meta.loc[ids, f"done_by_step_{t}"].to_numpy() == 0)
        steps, task = t, np.full(keep.sum(), "Can")
    else:
        sp = pd.read_csv(ROOT / "data" / "splits" / "armnetbench_splits.csv").set_index("episode_index")
        meta = pd.read_csv(ROOT / "data" / "processed" / "armnetbench_episodes_clean.csv").set_index("episode_index")
        ids, X, ch = build.load_prefix(dataset, tier, t * HZ)
        keep = (sp.loc[ids, "split"].to_numpy() == "dev") & (meta.loc[ids, f"running_at_{t}s"].to_numpy() == 1)
        steps, task = t * HZ, sp.loc[ids[keep], "task"].to_numpy()
    ids, X = ids[keep], X[keep]
    folds = sp.loc[ids]
    assert (folds.split == "dev").all(), "lockbox or excluded attempt in the rule data"
    y = 1 - folds.success.to_numpy()
    P = Prefix(dataset=dataset, tier=tier, steps=steps, hz=HZ, ids=ids, X=X, channels=ch, task=task)
    P.summaries = build.summarise(X, ch)
    return P, y, folds


def add_dtw(P: Prefix, y: np.ndarray) -> None:
    """S1 inputs, in shared physical units so no scaling is fitted: Can positions and finger gap in metres
    (cheap: gripper position and gap; full: also can position and gripper-to-can distance), downsampled to
    10 Hz; real arm: the six joint readings in degrees, downsampled to 5 Hz."""
    if P.dataset == "robomimic":
        parts = [P.chs("eef_pos", range(3)), gripper_gap(P)[:, :, None]]
        if P.tier == "full":
            parts += [P.chs("can_pos", range(3)), P.ch("can_to_eef_dist")[:, :, None]]
        Z = np.concatenate(parts, axis=2)[:, 1::2]
    else:
        Z = P.chs("joint_pos", range(6))[:, 3::4]
    P.dtw = dtw_matrix(Z, np.flatnonzero(y == 0))


# ================================================================ thresholds and validation
def task_thresholds(scores, y, task, per_task: bool) -> dict:
    """{task or None: {target: threshold}} from validation scores only. None = pooled over all tasks."""
    out = {None: {k: threshold_at(scores[y == 0], f) for k, f in FA_TARGETS.items()}}
    if per_task:
        for tk in np.unique(task):
            ok = (task == tk) & (y == 0)
            if ok.sum() >= MIN_TASK_SUCCESSES:
                out[tk] = {k: threshold_at(scores[ok], f) for k, f in FA_TARGETS.items()}
    return out


def thr_for(thr: dict, task: np.ndarray, key: str) -> np.ndarray:
    return np.array([thr.get(tk, thr[None])[key] for tk in task])


def detection(scores, y, task, thr, key) -> float:
    f = y == 1
    return float((scores[f] > thr_for(thr, task[f], key)).mean()) if f.any() else float("nan")


def run_rule(rule, P, y, groups, per_task, primary):
    """Nested leave-one-group-out for one rule. Returns prediction rows and fold notes."""
    rows, notes = [], []
    grid = rule.grid_for(P.dataset)
    for k in pd.unique(groups):
        te, tr = np.flatnonzero(groups == k), np.flatnonzero(groups != k)
        if len(np.unique(y[tr])) < 2:
            continue
        inner = groups[tr]
        best = None
        for params in grid:
            oof = np.full(len(tr), np.nan)
            for j in pd.unique(inner):
                v, fit_rows = tr[inner == j], tr[inner != j]
                if len(np.unique(y[fit_rows])) < 2:
                    continue
                st = rule.fit(P, fit_rows, y[fit_rows], params, per_task)
                oof[inner == j] = rule.score(st, P, v)
            ok = np.isfinite(oof)
            thr = task_thresholds(oof[ok], y[tr][ok], P.task[tr][ok], per_task)
            vdet = detection(oof[ok], y[tr][ok], P.task[tr][ok], thr, primary)
            if best is None or vdet > best[0] + 1e-12:
                best = (vdet, params, thr)
        vdet, params, thr = best
        st = rule.fit(P, tr, y[tr], params, per_task)
        sc = rule.score(st, P, te)
        tk = P.task[te]
        rows.append(pd.DataFrame({"id": P.ids[te], "fold": str(k), "y": y[te], "score": sc,
                                  **{f"thr_{key}": thr_for(thr, tk, key) for key in FA_TARGETS},
                                  "val_detection": vdet}))
        note = {"test_fold": str(k), "params": params, "validation_detection": vdet,
                "test_detection": detection(sc, y[te], tk, thr, primary),
                "per_task_thresholds": sorted(str(t) for t in thr if t is not None), **rule.describe(st)}
        if rule.id == "R9":
            note["tracking_share"] = float(RULES["R9"].ambiguous(P)[te].mean())
        notes.append(note)
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), notes


# ================================================================ main loop
def run(dataset: str, rule_ids: list[str], times: list[int]) -> None:
    t0 = time.time()
    RULES["R8"].fa = PRIMARY_FA[dataset]
    primary = f"fa{int(round(PRIMARY_FA[dataset] * 100)):02d}"
    out_rows: dict = {}
    info = {"dataset": dataset, "primary": primary, "bar_false_alarm_rate": BAR_FA,
            "min_task_successes": MIN_TASK_SUCCESSES, "runs": []}
    for tier in build.TIERS[dataset]:
        for t in times:
            P, y, folds = dev_prefix(dataset, tier, t)
            ids_here = [r for r in rule_ids if RULES[r].applies(dataset, tier)]
            if "S1" in ids_here:
                add_dtw(P, y)
            print(f"{dataset} {tier} t={t}: {len(y)} attempts ({y.mean():.0%} failures), "
                  f"{len(ids_here)} rules ({time.time() - t0:.0f} s)", flush=True)
            for variant, fold_col, per_task in VARIANTS[dataset]:
                groups = folds[fold_col].astype(str).to_numpy()
                for rid in ids_here:
                    df, notes = run_rule(RULES[rid], P, y, groups, per_task, primary)
                    model = rid if variant == "main" else f"{rid}_{variant}"
                    df.insert(0, "dataset", dataset)
                    df.insert(2, "tier", tier)
                    df.insert(3, "t", t)
                    df.insert(4, "model", model)
                    out_rows.setdefault((model, variant), []).append(df)
                    info["runs"].append({"rule": rid, "variant": variant, "tier": tier, "t": t, "folds": notes})
                    d = df.score > df[f"thr_{primary}"]
                    print(f"   {model:16s} val {df.val_detection.mean():.2f}  test det {d[df.y == 1].mean():.2f} "
                          f"fa {d[df.y == 0].mean():.2f}", flush=True)
    for (model, variant), parts in out_rows.items():
        df = pd.concat(parts, ignore_index=True)
        if variant == "main":
            predictions.write(df, dataset, model)
        else:
            predictions.write(df, dataset, model, out_dir=VARIANT_DIR)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"run_info_{dataset}.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["robomimic", "armnetbench", "all"], default="all")
    ap.add_argument("--rules", nargs="*", default=list(RULES))
    ap.add_argument("--times", nargs="*", type=int)
    a = ap.parse_args()
    for ds in (["robomimic", "armnetbench"] if a.dataset == "all" else [a.dataset]):
        run(ds, a.rules, a.times or TIMES[ds])
