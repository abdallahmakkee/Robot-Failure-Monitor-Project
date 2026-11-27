"""Task 07 (Abdallah): gradient-boosted trees (M3_gbt) and what it pays attention to (SHAP).

Runs through Christia's task 02 pipeline (scripts/task02_baselines.py) unchanged, so GBT is compared with
logistic regression and random forest under exactly the same rules:
    - same shared features (features/build.py), same frozen splits, development data only (no lockbox)
    - unseen-policy folds: leave one Can checkpoint or one real-arm policy out
    - nested CV: hyperparameters (Optuna, same 30-trial budget), thresholds at 5/10/20% false alarms and the
      deployment bar, and calibration are all chosen on validation folds inside the training data
    - class balance compared three ways at the headline time (none, class weights, undersampling); the option
      with the best validation score is used at the other times
Only the model is new: LightGBM, a gradient-boosted tree ensemble (trees built one after another, each one
correcting the mistakes of the trees before it).

Explanations (SHAP): LightGBM computes exact SHAP values itself (predict(..., pred_contrib=True)), so no extra
package is needed. For each dataset and tier we fit one model on all development data at the headline time and
report the features with the largest mean |SHAP|: which sensor readings push a prediction towards "failure".

Writes:
    reports/predictions/<dataset>_M3_gbt.csv     shared format, chosen balance only (for the combined table)
    reports/task07/all_balances_<dataset>.csv    every balance option (E8 comparison)
    reports/task07/comparison_<dataset>.md/.csv  GBT rows of the comparison table
    reports/task07/gbt_vs_<model>_<dataset>.csv  paired bootstrap of detection, GBT minus LR and RF
    reports/task07/shap_<dataset>_<tier>.csv     top features by mean |SHAP|
    reports/task07/run_info_<dataset>.json       chosen settings per fold

Usage (project folder, virtual environment active):
    python scripts/task07_gbt.py --dataset robomimic --quick     smoke test, a few minutes
    python scripts/task07_gbt.py --dataset all                   full run
    python scripts/task02_baselines.py --merge                   combined table with LR, RF, GBT and rules
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import task02_baselines as tb  # noqa: E402  (Christia's pipeline)
from features import predictions  # noqa: E402

OUT = ROOT / "reports" / "task07"
NAME = "M3_gbt"
PNORM = False          # E20 (analysis plan): --policy-norm sets this, NAME = M3_gbt_pnorm, OUT = reports/task07/pnorm
GRIP = False           # E21 (analysis plan): --gripper sets this, NAME = M3_gbt_grip, OUT = reports/task07/grip

# ------------------------------------------------------------------ plug GBT into the shared pipeline
_make_model, _suggest = tb.make_model, tb.suggest


def make_model(name: str, p: dict, class_weight):
    if name != "gbt":
        return _make_model(name, p, class_weight)
    return LGBMClassifier(
        n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
        min_child_samples=p["min_child_samples"], subsample=p["subsample"], subsample_freq=1,
        colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"], class_weight=class_weight,
        random_state=tb.SEED, n_jobs=4, verbose=-1)


def suggest(name: str, trial) -> dict:
    if name != "gbt":
        return _suggest(name, trial)
    return {"n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}


tb.make_model, tb.suggest = make_model, suggest   # tune() and fit() look these up at call time


# ======================================================================== run
def load(dataset: str):
    if dataset == "robomimic":
        meta, arrays = tb.load_can()
        split, mode = tb.can_splits(meta)
        tiers, times = ["cheap", "full"], tb.CAN_STEPS
        eligible = {s: meta[f"done_by_step_{s}"].to_numpy() == 0 for s in times}   # already succeeded -> dropped
        to_steps = {s: s for s in times}
    else:
        meta, arrays = tb.load_real()
        split, mode = tb.real_splits(meta)
        tiers, times = ["cheap"], tb.REAL_SECONDS
        eligible = {s: meta[f"running_at_{s}s"].to_numpy() == 1 for s in times}     # already ended -> dropped
        to_steps = {s: s * tb.REAL_HZ for s in times}
    if mode != "team":
        sys.exit(f"{dataset}: the frozen team splits are required (got {mode}).")
    return meta, arrays, split, tiers, times, eligible, to_steps


def policy_norm(X: np.ndarray, g: np.ndarray) -> np.ndarray:
    """E20: rescale every feature within its own policy (Can: checkpoint) as (x - median) / IQR.

    Uses only that policy's unlabelled attempts, so a new robot needs a batch of its own attempts but no labels.
    """
    Xn = np.empty_like(X)
    for grp in np.unique(g):
        m = g == grp
        q25, med, q75 = np.percentile(X[m], [25, 50, 75], axis=0)
        iqr = np.where(q75 - q25 > 1e-9, q75 - q25, 1.0)          # constant feature: leave the scale alone
        Xn[m] = (X[m] - med) / iqr
    return Xn


GRIP_NAMES = ["grip_err_last1s_mean", "grip_err_last1s_absmax", "grip_err_last1s_std", "grip_pos_speed_last1s",
              "grip_cmd_speed_last1s", "grip_grasp_time", "grip_err_after_grasp", "grip_closed_after_grasp"]


def gripper_features(steps: int, ids: pd.Series) -> np.ndarray:
    """E21: 8 gripper features (real arm, joint 5) from the first `steps` steps only, rows in the order of ids.

    Attempts that ended before T are absent from load_prefix and come back as NaN rows (dropped by the caller).
    """
    from features.build import load_prefix

    kept, X, ch = load_prefix("armnetbench", "cheap", steps)
    return pd.DataFrame(gripper_from_prefix(X, ch), index=kept).reindex(ids.to_numpy()).to_numpy(dtype=float)


def gripper_from_prefix(X: np.ndarray, ch: list[str]) -> np.ndarray:
    """The 8 E21 gripper features of prefixes X (n x T x C, real-arm cheap channels). Also used by serving/."""
    steps = X.shape[1]
    p, c, e = X[:, :, ch.index("joint_pos5")], X[:, :, ch.index("joint_cmd5")], X[:, :, ch.index("track_err5")]
    w = min(20, steps)                                                 # last 1 s at 20 Hz
    dp, dc = np.abs(np.diff(p, axis=1)), np.abs(np.diff(c, axis=1))
    if steps > 1:
        k = dc.argmax(1) + 1                                          # step where the command changed most
        after = np.arange(steps)[None, :] >= k[:, None]
        rows = np.arange(len(p))
        f = np.column_stack([
            e[:, -w:].mean(1), np.abs(e[:, -w:]).max(1), e[:, -w:].std(1),
            dp[:, -(w - 1):].mean(1) if w > 1 else np.zeros(len(p)),
            dc[:, -(w - 1):].mean(1) if w > 1 else np.zeros(len(p)),
            k / steps, (np.abs(e) * after).sum(1) / after.sum(1), p[:, -1] - p[rows, k]])
    else:
        f = np.zeros((len(p), len(GRIP_NAMES)))
    return f


def shap_top(dataset, tier, steps, X, y, params, balance, n=15) -> pd.DataFrame:
    """Mean |SHAP| per feature for one model fitted on all development data at the headline time."""
    from features.build import build_features

    names = list(build_features(dataset, tier, steps).columns) + (GRIP_NAMES if GRIP else [])
    model = tb.fit("gbt", params, X, y, balance)
    contrib = model.predict(X, pred_contrib=True)[:, :-1]           # last column is the bias term
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(contrib).mean(0),
                        "mean_shap_on_failures": contrib[y == 1].mean(0)})
    return imp.sort_values("mean_abs_shap", ascending=False).head(n).reset_index(drop=True)


def run(dataset: str, trials: int, times_wanted: list | None) -> None:
    t0 = time.time()
    meta, arrays, split, tiers, times, eligible, to_steps = load(dataset)
    head = tb.HEADLINE[dataset]
    times = [head] + [s for s in times if s != head and (times_wanted is None or s in times_wanted)]
    dev = (split == "dev").to_numpy()
    fa = tb.PRIMARY_FA[dataset]
    key = tb.primary_key(dataset)
    print(f"{dataset}: {dev.sum()} development attempts, trials = {trials}, times = {times}")

    preds, val_by_balance = [], {}
    info = {"dataset": dataset, "model": NAME, "trials": trials, "seed": tb.SEED, "folds": [],
            "chosen_balance": {}, "shap": {}}
    for tier in tiers:
        for s in times:
            X_all, feat_mode = tb.features(dataset, tier, to_steps[s], arrays, meta.id)
            assert feat_mode == "team", "shared feature module not found"
            if GRIP:
                X_all = np.hstack([X_all, gripper_features(to_steps[s], meta.id)])
            use =dev & eligible[s] & np.isfinite(X_all).all(1)
            X, y, g, ids = X_all[use], meta.y.to_numpy()[use], meta.group.to_numpy()[use], meta.id.to_numpy()[use]
            if PNORM:
                X = policy_norm(X, g)
            opts = tb.BALANCES if s == head else [info["chosen_balance"][tier]]
            for bal in opts:
                for test_grp in np.unique(g):
                    te = g == test_grp
                    best, s_val, y_val, g_val, vscore = tb.tune("gbt", X[~te], y[~te], g[~te], bal, fa, trials)
                    thr = {k: tb.threshold_at(s_val, y_val, f) for k, f in tb.FA_TARGETS.items()}
                    cal_method, cal = tb.choose_calibrator(s_val, y_val, g_val)
                    sc = tb.fit("gbt", best, X[~te], y[~te], bal).predict_proba(X[te])[:, 1]
                    preds.append(pd.DataFrame({
                        "dataset": dataset, "id": ids[te], "tier": tier, "t": s, "model": NAME, "balance": bal,
                        # clip: task 02's isotonic tie-break (+1e-6 x score) can give 1.000001
                        "fold": str(test_grp), "y": y[te], "score": sc, "prob": np.clip(cal(sc), 0, 1),
                        **{f"thr_{k}": v for k, v in thr.items()}}))
                    val_by_balance.setdefault((tier, bal), []).append(vscore)
                    info["folds"].append({"tier": tier, "t": s, "balance": bal, "test_group": str(test_grp),
                                          "params": best, "calibration": cal_method,
                                          "validation_detection": vscore, "thresholds": thr})
                    print(f"  {tier:5s} t={s:<3} {bal:11s} test={test_grp}: detection "
                          f"{tb.detection(sc, y[te], thr[key]):.2f} ({time.time() - t0:.0f} s)")
            if s == head:
                # chosen on validation folds only, never on test folds
                info["chosen_balance"][tier] = max(tb.BALANCES, key=lambda b: np.mean(val_by_balance[(tier, b)]))
                bal = info["chosen_balance"][tier]
                best, *_ = tb.tune("gbt", X, y, g, bal, fa, trials)
                top = shap_top(dataset, tier, to_steps[s], X, y, best, bal)
                OUT.mkdir(parents=True, exist_ok=True)
                top.to_csv(OUT / f"shap_{dataset}_{tier}.csv", index=False)
                info["shap"][tier] = {"t": s, "balance": bal, "params": best, "top5": top.feature.head(5).tolist()}

    pred = pd.concat(preds, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_csv(OUT / f"all_balances_{dataset}.csv", index=False)
    chosen = pred[[info["chosen_balance"][t] == b for t, b in zip(pred.tier, pred.balance)]]
    # experiments (E20, E21) stay in their own folder until the selection memo picks them
    path = predictions.write(chosen, dataset, NAME, out_dir=OUT if (PNORM or GRIP) else predictions.PRED_DIR)

    table = tb.summarise_preds(pred, dataset)
    table["chosen_balance"] = [info["chosen_balance"][r.tier] == r.balance for r in table.itertuples()]
    table.to_csv(OUT / f"comparison_{dataset}.csv", index=False)

    # paired bootstrap against Christia's models, same attempts, her chosen balance
    lines, rng = [], np.random.default_rng(tb.SEED)
    her_info = tb.OUT / f"run_info_{dataset}.json"
    her_bal = json.loads(her_info.read_text())["chosen_balance"] if her_info.exists() else {}
    others = (("M1_logreg", "logreg"), ("M2_rf", "rf")) + ((("M3_gbt", None),) if PNORM or GRIP else ())
    for other, short in others:
        f = tb.PRED_DIR / f"{dataset}_{other}.csv"
        if not f.exists():
            continue
        o = pd.read_csv(f)
        if short and "balance" in o:                                 # M3_gbt's file holds its chosen balance only
            o = o[[her_bal.get(f"{t}/{short}") == b for t, b in zip(o.tier, o.balance)]]
        diffs = []
        for (tier, t), d in pd.concat([chosen, o], ignore_index=True).groupby(["tier", "t"]):
            r = tb.paired(d, NAME, other, key, rng)
            if r:
                diffs.append({"tier": tier, "t": t, **r})
        pd.DataFrame(diffs).to_csv(OUT / f"gbt_vs_{other}_{dataset}.csv", index=False)
        if diffs:
            lines += [f"\n## GBT minus {other} (paired bootstrap, detection at {key})\n",
                      tb.md_table(pd.DataFrame(diffs).round(3))]

    info["minutes"] = round((time.time() - t0) / 60, 1)
    (OUT / f"run_info_{dataset}.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    shap_md = [f"\n## Top features by mean |SHAP| ({tier}, t = {head})\n\n"
               + tb.md_table(pd.read_csv(OUT / f"shap_{dataset}_{tier}.csv").round(4)) for tier in tiers]
    (OUT / f"comparison_{dataset}.md").write_text(
        f"# Task 07: gradient-boosted trees ({dataset})\n\n"
        f"Same pipeline as task 02 (features, splits, {trials} Optuna trials, thresholds and calibration from "
        f"validation folds only). Operating point: {fa:.0%} false alarms. Chosen balance: {info['chosen_balance']}.\n\n"
        + tb.md_table(table.round(3)) + "\n" + "\n".join(lines) + "\n" + "\n".join(shap_md) + "\n",
        encoding="utf-8")
    print(f"Done in {info['minutes']} min. Predictions: {path}. Table: {OUT / f'comparison_{dataset}.md'}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["robomimic", "armnetbench", "all"], default="robomimic")
    ap.add_argument("--trials", type=int, default=30, help="Optuna trials per fold (same budget as LR and RF)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 trials, headline time only")
    ap.add_argument("--policy-norm", action="store_true",
                    help="E20: rescale features within each policy (model M3_gbt_pnorm, outputs in reports/task07/pnorm)")
    ap.add_argument("--gripper", action="store_true",
                    help="E21: add 8 gripper features, real arm only (model M3_gbt_grip, outputs in reports/task07/grip)")
    a = ap.parse_args()
    if a.policy_norm and a.gripper:
        sys.exit("Run --policy-norm and --gripper separately (one pre-registered change at a time).")
    if a.policy_norm:
        PNORM, NAME, OUT = True, "M3_gbt_pnorm", OUT / "pnorm"
    if a.gripper:
        if a.dataset != "armnetbench":
            sys.exit("E21 is pre-registered for the real arm only: use --dataset armnetbench.")
        GRIP, NAME, OUT = True, "M3_gbt_grip", OUT / "grip"
    for ds in (["robomimic", "armnetbench"] if a.dataset == "all" else [a.dataset]):
        run(ds, 3 if a.quick else a.trials, [] if a.quick else None)
