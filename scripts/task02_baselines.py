"""Task 02 (Christia): logistic regression (M1) and random forest (M2) baselines and the comparison table.

Follows experiments/analysis_plan.md (E10, the ML ladder): failure = positive class, fixed early
prefixes only, unseen-policy splits, threshold chosen on validation folds only (nested CV) and then
applied unchanged to the test fold, same Optuna budget for both models, no SMOTE (class weights are
a tuning option instead), paired bootstrap by attempt for intervals.

Settings
    robomimic   cheap tier and full tier, development checkpoints 7, 9, 10, 12 only
                (leave-one-checkpoint-out); prediction steps 15, 30, 45, 60; operating point 5% false alarms
    armnetbench cheap tier only, development policies only (leave-one-policy-out);
                prediction times 2, 4, 5, 6, 8 s; operating point 10% false alarms

Lockbox (Can checkpoints 8 and 11, the 2 real-arm lockbox policies) and the 20% Can holdout are never
loaded into training or testing here.

Until Abdallah's splits and feature module are merged, the script runs in STUB mode:
    - features: simple per-channel summaries of the prefix (last, mean, std, min, max, last - first)
    - Can splits: lockbox = 8 and 11 (agreed), holdout = a temporary 20% per checkpoint (seed 490)
    - real arm: refused, because the lockbox policies are not chosen yet and we must not touch them
Stub results only check that the pipeline works. They are never reported. Re-run once the team
files are in.

Usage (from the project folder, virtual environment active):
    python scripts/task02_baselines.py --dataset robomimic --quick      # smoke test, a few minutes
    python scripts/task02_baselines.py --dataset robomimic              # full run, 30 trials
    python scripts/task02_baselines.py --dataset armnetbench            # needs data/splits/armnetbench_splits.csv
    python scripts/task02_baselines.py --dataset all

Outputs in reports/task02/:
    predictions_<dataset>.csv   one row per test attempt, model, tier and prediction time
    comparison_<dataset>.csv    the comparison table
    comparison_<dataset>.md     the same table, readable
    run_info_<dataset>.json     mode (stub or team), trials, seed, best parameters per fold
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROC = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "reports" / "task02"
CAN_FILE = ROOT / "data" / "raw" / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5"
REAL_DIR = ROOT / "data" / "raw" / "armnetbench"

SEED = 490
CAN_DEV = [7, 9, 10, 12]
CAN_LOCKBOX = [8, 11]
CAN_STEPS = [15, 30, 45, 60]          # 0.75, 1.5, 2.25, 3 s
REAL_HZ = 20
REAL_SECONDS = [2, 4, 5, 6, 8]
TARGET_FA = {"robomimic": 0.05, "armnetbench": 0.10}   # analysis plan, E1 and E2
HEADLINE = {"robomimic": 45, "armnetbench": 5}
BAR_FA = 0.021                         # deployment bar false-alarm rate (secondary column)
# Reference cell from the deployment bar: 300 attempts per hour, 5% failures.
# Cross-check against configs/costs_and_bar.json before reporting.
ATTEMPTS_PER_HOUR = 300
SUCCESS_SHARE = 0.95
N_BOOT = 1000


# ============================================================================ data
def load_can() -> tuple[pd.DataFrame, dict]:
    import h5py

    meta = pd.read_csv(PROC / "robomimic_attempts_clean.csv")
    keys = ["robot0_eef_pos", "robot0_gripper_qpos", "robot0_joint_pos", "robot0_joint_vel", "object"]
    arr = {k: [] for k in keys + ["actions"]}
    with h5py.File(CAN_FILE, "r") as f:
        for d in meta.demo:
            g = f["data"][d]
            for k in keys:
                arr[k].append(g["obs"][k][()])
            arr["actions"].append(g["actions"][()])
    arr = {k: np.stack(v).astype(float) for k, v in arr.items()}
    obj = arr.pop("object")
    rel = obj[:, :, 0:7].copy()
    rel[:, 0, :] = rel[:, 1, :]       # team rule: skip object[0, 0:7] (junk at step 0)
    can_pos = obj[:, :, 7:10]         # absolute can position (task 01 finding)
    cheap = np.concatenate([arr["robot0_eef_pos"], arr["robot0_gripper_qpos"], arr["robot0_joint_pos"],
                            arr["robot0_joint_vel"], arr["actions"]], axis=2)
    full_extra = np.concatenate([can_pos, rel[:, :, 0:3],
                                 np.linalg.norm(rel[:, :, 0:3], axis=2, keepdims=True)], axis=2)
    meta = meta.rename(columns={"demo": "id"})
    meta["group"] = meta.checkpoint
    meta["y"] = 1 - meta.success      # failure = positive
    return meta, {"cheap": cheap, "full": np.concatenate([cheap, full_extra], axis=2)}


def load_real() -> tuple[pd.DataFrame, dict]:
    meta = pd.read_csv(PROC / "armnetbench_episodes_clean.csv")
    horizon = max(REAL_SECONDS) * REAL_HZ
    files = sorted((REAL_DIR / "data").rglob("*.parquet"))
    fr = pd.concat([pd.read_parquet(p, columns=["episode_index", "frame_index", "observation.state", "action"])
                    for p in files], ignore_index=True)
    fr = fr[fr.episode_index.isin(meta.episode_index) & (fr.frame_index < horizon)]
    pos = {e: i for i, e in enumerate(meta.episode_index)}
    s = np.stack(fr["observation.state"].to_numpy()).astype(float)
    a = np.stack(fr["action"].to_numpy()).astype(float)
    X = np.full((len(meta), horizon, 18), np.nan)
    r, c = fr.episode_index.map(pos).to_numpy(), fr.frame_index.to_numpy()
    X[r, c, 0:6], X[r, c, 6:12], X[r, c, 12:18] = s, a, a - s   # positions, commands, tracking error
    meta = meta.rename(columns={"episode_index": "id"})
    meta["group"] = meta.policy_type
    meta["y"] = 1 - meta.success
    return meta, {"cheap": X}


# ======================================================================== splits
def can_splits(meta: pd.DataFrame) -> tuple[pd.Series, str]:
    f = SPLITS / "robomimic_splits.csv"
    if f.exists():
        s = pd.read_csv(f).set_index("demo").split
        return meta.id.map(s), "team"
    split = pd.Series("unused", index=meta.index)
    split[meta.checkpoint.isin(CAN_LOCKBOX)] = "lockbox"
    rng = np.random.default_rng(SEED)
    for ck in CAN_DEV:
        for lab in (0, 1):
            idx = meta.index[(meta.checkpoint == ck) & (meta.y == lab)].to_numpy()
            hold = rng.choice(idx, size=int(round(0.2 * len(idx))), replace=False)
            split[idx] = "dev"
            split[hold] = "holdout"
    return split, "stub"


def real_splits(meta: pd.DataFrame) -> tuple[pd.Series, str]:
    f = SPLITS / "armnetbench_splits.csv"
    if not f.exists():
        sys.exit("armnetbench: data/splits/armnetbench_splits.csv not found. The lockbox policies are "
                 "chosen by Abdallah; the script will not guess them, so the lockbox stays untouched.")
    s = pd.read_csv(f).set_index("episode_index").split
    return meta.id.map(s), "team"


# ====================================================================== features
def summarise(X: np.ndarray) -> np.ndarray:
    """Per-channel summaries of a fixed prefix (n x T x C -> n x 6C)."""
    return np.concatenate([X[:, -1], X.mean(1), X.std(1), X.min(1), X.max(1), X[:, -1] - X[:, 0]], axis=1)


def features(dataset: str, tier: str, steps: int, arrays: dict, ids: pd.Series) -> tuple[np.ndarray, str]:
    """Team feature module if merged, otherwise the stub.

    Expected team interface (agree with Abdallah, then adjust this one function):
        features.build.build_features(dataset, tier, prefix_steps) -> DataFrame indexed by attempt id
    """
    try:
        from features.build import build_features  # noqa: WPS433
    except ImportError:
        return summarise(arrays[tier][:, :steps]), "stub"
    df = build_features(dataset=dataset, tier=tier, prefix_steps=steps)
    return df.reindex(ids.to_numpy()).to_numpy(dtype=float), "team"


# ===================================================================== models
def make_model(name: str, p: dict):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=p["C"], class_weight=p["class_weight"], max_iter=3000))
    return RandomForestClassifier(
        n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"], class_weight=p["class_weight"], n_jobs=-1, random_state=SEED)


def suggest(name: str, trial) -> dict:
    if name == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
    return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=100),
            "max_depth": trial.suggest_categorical("max_depth", [4, 8, 16, None]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20, log=True),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.6]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"])}


def threshold_at(scores: np.ndarray, y: np.ndarray, fa: float) -> float:
    """Score above which an alarm fires so that share `fa` of successes alarm."""
    return float(np.quantile(scores[y == 0], 1 - fa))


def detection(scores, y, thr) -> float:
    return float((scores[y == 1] > thr).mean())


def inner_oof(name, p, X, y, g) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-group-out scores inside the training groups (validation folds)."""
    oof = np.full(len(y), np.nan)
    for grp in np.unique(g):
        val = g == grp
        if y[~val].min() == y[~val].max():
            continue
        m = make_model(name, p).fit(X[~val], y[~val])
        oof[val] = m.predict_proba(X[val])[:, 1]
    return oof, ~np.isnan(oof)


def tune(name, X, y, g, fa, trials) -> tuple[dict, float, float]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        p = suggest(name, trial)
        oof, ok = inner_oof(name, p, X, y, g)
        dets = []
        for grp in np.unique(g[ok]):
            v = ok & (g == grp)
            if 0 < y[v].sum() < v.sum():
                dets.append(detection(oof[v], y[v], threshold_at(oof[v], y[v], fa)))
        return float(np.mean(dets)) if dets else 0.0

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    best = suggest(name, optuna.trial.FixedTrial(study.best_params))
    oof, ok = inner_oof(name, best, X, y, g)
    # Thresholds come from the pooled validation-fold scores only, never from the test fold.
    return best, threshold_at(oof[ok], y[ok], fa), threshold_at(oof[ok], y[ok], BAR_FA)


# ================================================================= evaluation
def boot_ci(fn, n, rng) -> tuple[float, float]:
    vals = [fn(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def summarise_preds(pred: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for (tier, t, model), d in pred.groupby(["tier", "t", "model"], sort=True):
        y, s, al, ab = d.y.to_numpy(), d.score.to_numpy(), d.alarm.to_numpy(), d.alarm_bar.to_numpy()

        def det(i, a=al):
            return a[i][y[i] == 1].mean() if (y[i] == 1).any() else np.nan

        def far(i, a=al):
            return a[i][y[i] == 0].mean() if (y[i] == 0).any() else np.nan

        lo, hi = boot_ci(det, len(y), rng)
        flo, fhi = boot_ci(far, len(y), rng)
        fa = far(np.arange(len(y)))
        fold_auc = [roc_auc_score(f.y, f.score) for _, f in d.groupby("fold") if f.y.nunique() == 2]
        rows.append({
            "dataset": dataset, "tier": tier, "t": t, "model": model,
            "n_test": len(y), "n_failures": int(y.sum()),
            "roc_auc_pooled": roc_auc_score(y, s), "roc_auc_fold_mean": float(np.mean(fold_auc)),
            f"detection_at_{int(TARGET_FA[dataset] * 100)}pct_fa": det(np.arange(len(y))),
            "detection_ci_low": lo, "detection_ci_high": hi,
            "false_alarm_rate_test": fa, "fa_ci_low": flo, "fa_ci_high": fhi,
            "false_alarms_per_hour": fa * ATTEMPTS_PER_HOUR * SUCCESS_SHARE,
            "fa_per_hour_ci_low": flo * ATTEMPTS_PER_HOUR * SUCCESS_SHARE,
            "fa_per_hour_ci_high": fhi * ATTEMPTS_PER_HOUR * SUCCESS_SHARE,
            "detection_at_bar_2.1pct_fa": det(np.arange(len(y)), ab),
            "fa_per_hour_at_bar": far(np.arange(len(y)), ab) * ATTEMPTS_PER_HOUR * SUCCESS_SHARE,
        })
    table = pd.DataFrame(rows)
    # Paired difference RF - LR on the same attempts ("beats" = interval above 0, analysis plan).
    diffs = []
    for (tier, t), d in pred.groupby(["tier", "t"]):
        w = d.pivot_table(index="id", columns="model", values="alarm")
        yy = d.drop_duplicates("id").set_index("id").y.reindex(w.index).to_numpy()
        if not {"logreg", "rf"} <= set(w.columns):
            continue
        a_lr, a_rf = w["logreg"].to_numpy(), w["rf"].to_numpy()

        def diff(i):
            f = yy[i] == 1
            return a_rf[i][f].mean() - a_lr[i][f].mean() if f.any() else np.nan

        lo, hi = boot_ci(diff, len(yy), rng)
        diffs.append({"tier": tier, "t": t, "rf_minus_lr_detection": diff(np.arange(len(yy))),
                      "diff_ci_low": lo, "diff_ci_high": hi,
                      "verdict": "RF beats LR" if lo > 0 else ("LR beats RF" if hi < 0 else "no clear difference")})
    return table.merge(pd.DataFrame(diffs), on=["tier", "t"], how="left")


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional tabulate package."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def run(dataset: str, trials: int, times: list[int] | None) -> None:
    t0 = time.time()
    if dataset == "robomimic":
        meta, arrays = load_can()
        split, split_mode = can_splits(meta)
        tiers, steps = ["cheap", "full"], CAN_STEPS
        eligible = {s: meta[f"done_by_step_{s}"].to_numpy() == 0 for s in steps}
        to_steps = {s: s for s in steps}
    else:
        meta, arrays = load_real()
        split, split_mode = real_splits(meta)
        tiers, steps = ["cheap"], REAL_SECONDS
        eligible = {s: meta[f"running_at_{s}s"].to_numpy() == 1 for s in steps}
        to_steps = {s: s * REAL_HZ for s in steps}
    if times:
        steps = [s for s in steps if s in times]
    dev = (split == "dev").to_numpy()
    assert not (dev & split.isin(["lockbox", "holdout"]).to_numpy()).any()
    if dataset == "robomimic":
        assert not meta.checkpoint[dev].isin(CAN_LOCKBOX).any(), "lockbox checkpoint in development data"
    fa = TARGET_FA[dataset]
    print(f"{dataset}: {dev.sum()} development attempts, splits = {split_mode}, trials = {trials}")

    preds, info = [], {"dataset": dataset, "split_mode": split_mode, "trials": trials, "seed": SEED,
                       "target_fa": fa, "best_params": []}
    for tier in tiers:
        for s in steps:
            X_all, feat_mode = features(dataset, tier, to_steps[s], arrays, meta.id)
            info["feature_mode"] = feat_mode
            use = dev & eligible[s]
            X, y, g, ids = X_all[use], meta.y.to_numpy()[use], meta.group.to_numpy()[use], meta.id.to_numpy()[use]
            for model in ["logreg", "rf"]:
                for test_grp in np.unique(g):
                    te = g == test_grp
                    best, thr, thr_bar = tune(model, X[~te], y[~te], g[~te], fa, trials)
                    m = make_model(model, best).fit(X[~te], y[~te])
                    sc = m.predict_proba(X[te])[:, 1]
                    preds.append(pd.DataFrame({
                        "id": ids[te], "tier": tier, "t": s, "model": model, "fold": str(test_grp),
                        "y": y[te], "score": sc, "alarm": (sc > thr).astype(int),
                        "alarm_bar": (sc > thr_bar).astype(int), "threshold": thr}))
                    info["best_params"].append({"tier": tier, "t": s, "model": model, "test_group": str(test_grp),
                                                "params": best, "threshold": thr})
                    print(f"  {tier:5s} t={s:<3} {model:6s} test={test_grp}: "
                          f"detection {detection(sc, y[te], thr):.2f} ({time.time() - t0:.0f} s)")
    pred = pd.concat(preds, ignore_index=True)
    table = summarise_preds(pred, dataset)
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_csv(OUT / f"predictions_{dataset}.csv", index=False)
    table.to_csv(OUT / f"comparison_{dataset}.csv", index=False)
    head = (f"# Task 02 comparison: {dataset}\n\nSplits: {split_mode}. Features: {info['feature_mode']}. "
            f"Operating point: {fa:.0%} false alarms (threshold from validation folds). "
            f"Headline time: {HEADLINE[dataset]}.\n")
    if "stub" in (split_mode, info["feature_mode"]):
        head += "\n**STUB RUN: pipeline check only, do not report these numbers.**\n"
    (OUT / f"comparison_{dataset}.md").write_text(head + "\n" + md_table(table.round(3)) + "\n", encoding="utf-8")
    info["minutes"] = round((time.time() - t0) / 60, 1)
    (OUT / f"run_info_{dataset}.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"Done in {info['minutes']} min. Table: {OUT / f'comparison_{dataset}.md'}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["robomimic", "armnetbench", "all"], default="robomimic")
    ap.add_argument("--trials", type=int, default=30, help="Optuna trials per model and fold (plan: 30)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 trials, headline time only")
    ap.add_argument("--times", type=int, nargs="*", help="only these prediction times (steps or seconds)")
    a = ap.parse_args()
    for ds in (["robomimic", "armnetbench"] if a.dataset == "all" else [a.dataset]):
        run(ds, 3 if a.quick else a.trials, [HEADLINE[ds]] if a.quick else a.times)
