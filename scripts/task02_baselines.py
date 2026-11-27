"""Task 02 (Christia): logistic regression (M1) and random forest (M2), and the comparison table.

Follows experiments/analysis_plan.md and Checklist task 02:
    - failure = positive class; fixed early prefixes only; unseen-policy folds (leave one checkpoint or
      one policy out), development data only (the lockbox, including the 20% Can holdout, is never read)
    - nested CV: hyperparameters, thresholds and calibration are chosen on validation folds inside the
      training data, then applied unchanged to the test fold
    - same Optuna budget for every model (30 trials, Tab 1 "Fairness")
    - class balance compared three ways (E8): no resampling, class weights, undersampling the failures
      (the majority class). No SMOTE. All three are run at the headline time; the option with the best
      validation score is used at the other times.
    - calibration (E9): Platt or isotonic, chosen and fitted on validation-fold scores only; Brier score,
      expected calibration error and a reliability diagram per setting
    - detection at 5%, 10% and 20% false alarms and at the deployment bar; false alarms per hour; precision
      reweighted to 5%, 10% and 20% failures; ROC-AUC and PR-AUC; bootstrap 95% intervals by attempt;
      paired bootstrap RF vs LR ("beats" = interval above 0)
    - all constants come from configs/costs_and_bar.json (cost weights, reference cell, operating points,
      bootstrap settings)

Prediction files use the proposed shared format (one row per test attempt and setting), written to
reports/predictions/<dataset>_<model>.csv so teammates' files can sit next to them:
    dataset, id, tier, t, model, balance, fold, y, score, prob, thr_fa05, thr_fa10, thr_fa20, thr_bar
`score` is the raw model output (higher = more likely to fail); `thr_*` are the thresholds chosen on
validation folds for that test fold; `prob` is the calibrated risk (optional for other models).

Until Abdallah's splits and feature module are merged, the script runs in STUB mode (see `features` and
`can_splits`). Stub numbers are a pipeline check only and are never reported. The real arm is refused
without the team splits file, so the lockbox policies are never guessed.

Usage (project folder, virtual environment active):
    python scripts/task02_baselines.py --dataset robomimic --quick      smoke test, a few minutes
    python scripts/task02_baselines.py --dataset robomimic              full run
    python scripts/task02_baselines.py --dataset armnetbench            needs data/splits/armnetbench_splits.csv
    python scripts/task02_baselines.py --merge                          one table with every model in reports/predictions/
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
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROC = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "reports" / "task02"
PRED_DIR = ROOT / "reports" / "predictions"
CAN_FILE = ROOT / "data" / "raw" / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5"
REAL_DIR = ROOT / "data" / "raw" / "armnetbench"

# ------------------------------------------------------------------ settings from the frozen config
CFG = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))
CELL = CFG["reference_cell"]
SUCCESSES_PER_HOUR = CELL["attempts_per_hour"] * (1 - CELL["failure_rate"])
BAR_FA = CFG["deployment_bar"]["max_false_alarms_per_hour"] / SUCCESSES_PER_HOUR   # about 2.1%
OPS = CFG["primary_operating_points"]
PRIMARY_FA = {"robomimic": OPS["simulation_can"]["false_alarm_rate"], "armnetbench": OPS["real_arm"]["false_alarm_rate"]}
FA_TARGETS = {f"fa{int(round(f * 100)):02d}": f for f in OPS["secondary_false_alarm_rates"]}
FA_TARGETS["bar"] = BAR_FA
REF_FAILURE_RATES = CFG["reference_failure_rates"]
N_BOOT = CFG["bootstrap"]["resamples"]
SEED = CFG["bootstrap"]["seed"]

CAN_DEV = [7, 9, 10, 12]
CAN_LOCKBOX = [8, 11]
CAN_HZ = REAL_HZ = 20
CAN_STEPS = [15, 30, 45, 60]
REAL_SECONDS = [2, 4, 5, 6, 8]
HEADLINE = {"robomimic": int(round(OPS["simulation_can"]["time_s"] * CAN_HZ)), "armnetbench": OPS["real_arm"]["time_s"]}
BALANCES = ["none", "weights", "undersample"]
MODEL_NAMES = {"logreg": "M1_logreg", "rf": "M2_rf"}
RULE_PREFIXES = ("R", "S", "T")       # Rasha's rules R0-R9, S1, T1


def primary_key(dataset: str) -> str:
    return f"fa{int(round(PRIMARY_FA[dataset] * 100)):02d}"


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
    # STUB: lockbox checkpoints as agreed; a temporary 20% holdout per checkpoint stands in for the
    # lockbox share of the development checkpoints until the team file exists.
    split = pd.Series("unused", index=meta.index)
    split[meta.checkpoint.isin(CAN_LOCKBOX)] = "lockbox"
    rng = np.random.default_rng(SEED)
    for ck in CAN_DEV:
        for lab in (0, 1):
            idx = meta.index[(meta.checkpoint == ck) & (meta.y == lab)].to_numpy()
            hold = rng.choice(idx, size=int(round(0.2 * len(idx))), replace=False)
            split[idx] = "dev"
            split[hold] = "lockbox"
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
    """Per-channel summaries of a fixed prefix (n x T x C -> n x 6C): last, mean, std, min, max, change."""
    return np.concatenate([X[:, -1], X.mean(1), X.std(1), X.min(1), X.max(1), X[:, -1] - X[:, 0]], axis=1)


def features(dataset: str, tier: str, steps: int, arrays: dict, ids: pd.Series) -> tuple[np.ndarray, str]:
    """Team feature module (features/build.py) if present, otherwise the stub.

    Interface: features.build.build_features(dataset, tier, prefix_steps) -> DataFrame indexed by attempt id.
    Attempts the module drops (the real arm ended before T) come back as NaN rows; callers drop them.
    """
    if not (ROOT / "features" / "build.py").exists():     # a real import error must not fall back silently
        return summarise(arrays[tier][:, :steps]), "stub"
    from features.build import build_features  # noqa: WPS433
    df = build_features(dataset=dataset, tier=tier, prefix_steps=steps)
    return df.reindex(ids.to_numpy()).to_numpy(dtype=float), "team"


# ===================================================================== models
def make_model(name: str, p: dict, class_weight):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], class_weight=class_weight, max_iter=3000))
    return RandomForestClassifier(
        n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"], class_weight=class_weight, n_jobs=-1, random_state=SEED)


def suggest(name: str, trial) -> dict:
    if name == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=100),
            "max_depth": trial.suggest_categorical("max_depth", [4, 8, 16, None]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20, log=True),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.6])}


def fit(name: str, p: dict, X, y, balance: str):
    """Fit with one of the three class-balance options (E8). No synthetic samples are ever created."""
    if balance == "undersample":
        rng = np.random.default_rng(SEED)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        major, minor = (pos, neg) if len(pos) > len(neg) else (neg, pos)
        keep = np.sort(np.concatenate([minor, rng.choice(major, size=len(minor), replace=False)]))
        X, y = X[keep], y[keep]
    return make_model(name, p, "balanced" if balance == "weights" else None).fit(X, y)


def threshold_at(scores, y, fa: float) -> float:
    """Score above which an alarm fires, so that share `fa` of successes alarm."""
    return float(np.quantile(scores[y == 0], 1 - fa))


def detection(scores, y, thr) -> float:
    return float((scores[y == 1] > thr).mean())


def inner_oof(name, p, X, y, g, balance) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-group-out scores inside the training groups (the validation folds)."""
    oof = np.full(len(y), np.nan)
    for grp in np.unique(g):
        val = g == grp
        if y[~val].min() == y[~val].max():
            continue
        oof[val] = fit(name, p, X[~val], y[~val], balance).predict_proba(X[val])[:, 1]
    return oof, ~np.isnan(oof)


def tune(name, X, y, g, balance, fa, trials):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def val_score(oof, ok):
        dets = []
        for grp in np.unique(g[ok]):
            v = ok & (g == grp)
            if 0 < y[v].sum() < v.sum():
                dets.append(detection(oof[v], y[v], threshold_at(oof[v], y[v], fa)))
        return float(np.mean(dets)) if dets else 0.0

    def objective(trial):
        return val_score(*inner_oof(name, suggest(name, trial), X, y, g, balance))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    best = suggest(name, optuna.trial.FixedTrial(study.best_params))
    oof, ok = inner_oof(name, best, X, y, g, balance)
    return best, oof[ok], y[ok], g[ok], val_score(oof, ok)


# ================================================================ calibration
def _logit(s):
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return np.log(s / (1 - s))


def fit_calibrator(s, y, method):
    if method == "platt":
        m = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(s)[:, None], y)
        return lambda z: m.predict_proba(_logit(z)[:, None])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
    # Isotonic regression is a step function, so many attempts share one calibrated risk. A threshold that falls
    # on such a step then silences the whole block at once (found Nov 26: cheap-only fell to 1.5% false alarms
    # instead of 5% in task 03). A tiny strictly increasing term keeps the raw-score order inside each step;
    # it moves no risk by more than 1e-6, so Brier, ECE and the reliability diagram are unchanged.
    # Fixed Nov 27 (found by Abdallah): adding the term on top let risks reach 1.000001, which the shared checker
    # rejects. Shrinking the isotonic part by the same amount keeps every risk inside [0, 1] for raw scores in [0, 1],
    # without clipping (clipping would put all top attempts at exactly 1.0 and bring the ties back).
    return lambda z: (1 - 1e-6) * iso.predict(z) + 1e-6 * np.asarray(z, dtype=float)


def choose_calibrator(s, y, g):
    """Platt or isotonic, whichever has the lower Brier score across the validation folds."""
    briers = {}
    for method in ("platt", "isotonic"):
        b = []
        for grp in np.unique(g):
            v = g == grp
            if y[~v].min() == y[~v].max():
                continue
            b.append(np.mean((fit_calibrator(s[~v], y[~v], method)(s[v]) - y[v]) ** 2))
        briers[method] = np.mean(b) if b else np.inf
    method = min(briers, key=briers.get)
    return method, fit_calibrator(s, y, method)


def ece(prob, y, bins=10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(prob[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


# ================================================================= evaluation
def boot_ci(fn, n, rng) -> tuple[float, float]:
    vals = [fn(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def precision_at(det, fa, failure_rate) -> float:
    """Precision after reweighting the test attempts to a given failure rate (Tab 1, class balance)."""
    tp, fp = det * failure_rate, fa * (1 - failure_rate)
    return float(tp / (tp + fp)) if tp + fp > 0 else np.nan


def summarise_preds(pred: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """One row per (tier, time, model, balance), reading only the shared prediction-file columns."""
    rng = np.random.default_rng(SEED)
    key = primary_key(dataset)
    rows = []
    group_cols = ["tier", "t", "model"] + (["balance"] if "balance" in pred else [])
    for keys, d in pred.groupby(group_cols, sort=True, dropna=False):
        y, s = d.y.to_numpy(), d.score.to_numpy()
        alarms = {k: (d.score > d[f"thr_{k}"]).to_numpy() for k in FA_TARGETS if f"thr_{k}" in d}
        al = alarms[key]

        def det(i, a=al):
            return a[i][y[i] == 1].mean() if (y[i] == 1).any() else np.nan

        def far(i, a=al):
            return a[i][y[i] == 0].mean() if (y[i] == 0).any() else np.nan

        idx = np.arange(len(y))
        d0, f0 = det(idx), far(idx)
        lo, hi = boot_ci(det, len(y), rng)
        flo, fhi = boot_ci(far, len(y), rng)
        row = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        row.update({
            "dataset": dataset, "n_test": len(y), "n_failures": int(y.sum()),
            "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
            "roc_auc_fold_mean": float(np.mean([roc_auc_score(f.y, f.score) for _, f in d.groupby("fold")
                                                if f.y.nunique() == 2])),
            f"detection_{key}": d0, "detection_ci_low": lo, "detection_ci_high": hi,
            "false_alarm_rate": f0, "fa_ci_low": flo, "fa_ci_high": fhi,
            "false_alarms_per_hour": f0 * SUCCESSES_PER_HOUR,
            "fa_per_hour_ci_low": flo * SUCCESSES_PER_HOUR, "fa_per_hour_ci_high": fhi * SUCCESSES_PER_HOUR,
        })
        for k, a in alarms.items():
            if k != key:
                row[f"detection_{k}"] = det(idx, a)
        row["fa_per_hour_at_bar"] = far(idx, alarms["bar"]) * SUCCESSES_PER_HOUR if "bar" in alarms else np.nan
        for r in REF_FAILURE_RATES:
            row[f"precision_at_{int(r * 100)}pct_failures"] = precision_at(d0, f0, r)
        if "prob" in d and d.prob.notna().all():
            p = d.prob.to_numpy()
            row.update({"brier": float(np.mean((p - y) ** 2)), "ece": ece(p, y)})
        rows.append(row)
    return pd.DataFrame(rows)


def paired(pred: pd.DataFrame, a: str, b: str, key: str, rng) -> dict | None:
    """Paired bootstrap of detection(a) - detection(b) on the same attempts."""
    w = pred[pred.model.isin([a, b])].assign(alarm=lambda d: (d.score > d[f"thr_{key}"]).astype(int))
    w = w.pivot_table(index="id", columns="model", values="alarm")
    if not {a, b} <= set(w.columns):
        return None
    w = w.dropna()
    yy = pred.drop_duplicates("id").set_index("id").y.reindex(w.index).to_numpy()
    xa, xb = w[a].to_numpy(), w[b].to_numpy()

    def diff(i):
        f = yy[i] == 1
        return xa[i][f].mean() - xb[i][f].mean() if f.any() else np.nan

    d0 = diff(np.arange(len(yy)))
    lo, hi = boot_ci(diff, len(yy), rng)
    verdict = f"{a} beats {b}" if lo > 0 else (f"{b} beats {a}" if hi < 0 else "no clear difference")
    if lo > 0 and d0 >= 0.05:
        verdict = f"{a} clearly beats {b}"
    return {"comparison": f"{a} - {b}", "detection_difference": d0, "diff_ci_low": lo, "diff_ci_high": hi,
            "verdict": verdict}


def reliability_plot(pred: pd.DataFrame, dataset: str, t) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = pred[(pred.t == t) & pred.prob.notna()]
    combos = sorted(d.groupby(["tier", "model"]).groups)
    if not combos:
        return
    fig, axes = plt.subplots(1, len(combos), figsize=(4 * len(combos), 4), squeeze=False)
    for ax, (tier, model) in zip(axes[0], combos):
        x = d[(d.tier == tier) & (d.model == model)]
        bins = pd.cut(x.prob, np.linspace(0, 1, 11), include_lowest=True)
        g = x.groupby(bins, observed=True).agg(pred_mean=("prob", "mean"), obs=("y", "mean"), n=("y", "size"))
        ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8)
        ax.plot(g.pred_mean, g.obs, marker="o")
        ax.set_title(f"{tier}, {model}\nBrier {np.mean((x.prob - x.y) ** 2):.3f}, ECE {ece(x.prob.to_numpy(), x.y.to_numpy()):.3f}",
                     fontsize=9)
        ax.set_xlabel("predicted failure risk")
        ax.set_ylabel("observed failure rate")
    fig.suptitle(f"{dataset}: reliability at t = {t} (unseen-policy test folds)")
    fig.tight_layout()
    fig.savefig(OUT / f"reliability_{dataset}.png", dpi=130)
    plt.close(fig)


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional tabulate package."""
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


# ======================================================================== run
def run(dataset: str, trials: int, times: list | None, balances: list[str]) -> None:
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
    head = HEADLINE[dataset]
    steps = [head] + [s for s in steps if s != head and (times is None or s in times)]
    dev = (split == "dev").to_numpy()
    if dataset == "robomimic":
        assert not meta.checkpoint[dev].isin(CAN_LOCKBOX).any(), "lockbox checkpoint in development data"
    fa = PRIMARY_FA[dataset]
    print(f"{dataset}: {dev.sum()} development attempts, splits = {split_mode}, trials = {trials}, "
          f"balance options = {balances}")

    preds, info = [], {"dataset": dataset, "split_mode": split_mode, "trials": trials, "seed": SEED,
                       "primary_false_alarm_rate": fa, "bar_false_alarm_rate": BAR_FA, "folds": [],
                       "chosen_balance": {}}
    val_by_balance: dict = {}
    for tier in tiers:
        for s in steps:
            X_all, feat_mode = features(dataset, tier, to_steps[s], arrays, meta.id)
            info["feature_mode"] = feat_mode
            use = dev & eligible[s] & np.isfinite(X_all).all(1)      # rows the feature module dropped
            X, y, g, ids = X_all[use], meta.y.to_numpy()[use], meta.group.to_numpy()[use], meta.id.to_numpy()[use]
            for model in ["logreg", "rf"]:
                opts = balances if s == head else [info["chosen_balance"][f"{tier}/{model}"]]
                for bal in opts:
                    for test_grp in np.unique(g):
                        te = g == test_grp
                        best, s_val, y_val, g_val, vscore = tune(model, X[~te], y[~te], g[~te], bal, fa, trials)
                        thr = {k: threshold_at(s_val, y_val, f) for k, f in FA_TARGETS.items()}
                        cal_method, cal = choose_calibrator(s_val, y_val, g_val)
                        sc = fit(model, best, X[~te], y[~te], bal).predict_proba(X[te])[:, 1]
                        preds.append(pd.DataFrame({
                            "dataset": dataset, "id": ids[te], "tier": tier, "t": s, "model": MODEL_NAMES[model],
                            "balance": bal, "fold": str(test_grp), "y": y[te], "score": sc, "prob": cal(sc),
                            **{f"thr_{k}": v for k, v in thr.items()}}))
                        val_by_balance.setdefault((tier, model, bal), []).append(vscore)
                        info["folds"].append({"tier": tier, "t": s, "model": model, "balance": bal,
                                              "test_group": str(test_grp), "params": best, "calibration": cal_method,
                                              "validation_detection": vscore, "thresholds": thr})
                        print(f"  {tier:5s} t={s:<3} {model:6s} {bal:11s} test={test_grp}: "
                              f"detection {detection(sc, y[te], thr[primary_key(dataset)]):.2f} "
                              f"({time.time() - t0:.0f} s)")
                if s == head:
                    # Chosen on validation folds only (mean inner detection), never on test folds.
                    pick = max(balances, key=lambda b: np.mean(val_by_balance[(tier, model, b)]))
                    info["chosen_balance"][f"{tier}/{model}"] = pick

    pred = pd.concat(preds, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for m, d in pred.groupby("model"):
        d.to_csv(PRED_DIR / f"{dataset}_{m}.csv", index=False)

    table = summarise_preds(pred, dataset)
    table["chosen_balance"] = [info["chosen_balance"].get(f"{r.tier}/{'logreg' if r.model == 'M1_logreg' else 'rf'}") == r.balance
                               for r in table.itertuples()]
    chosen = pred[[info["chosen_balance"][f"{r.tier}/{'logreg' if r.model == 'M1_logreg' else 'rf'}"] == r.balance
                   for r in pred[["tier", "model", "balance"]].itertuples()]]
    rng = np.random.default_rng(SEED)
    diffs = []
    for (tier, t), d in chosen.groupby(["tier", "t"]):
        r = paired(d, "M2_rf", "M1_logreg", primary_key(dataset), rng)
        if r:
            diffs.append({"tier": tier, "t": t, **r})
    diffs = pd.DataFrame(diffs)
    table.to_csv(OUT / f"comparison_{dataset}.csv", index=False)
    diffs.to_csv(OUT / f"ladder_{dataset}.csv", index=False)
    reliability_plot(chosen, dataset, head)

    stub = "stub" in (split_mode, info["feature_mode"])
    text = [f"# Task 02 comparison: {dataset}\n",
            f"Splits: {split_mode}. Features: {info['feature_mode']}. Optuna trials per model and fold: {trials}.",
            f"Operating point: {fa:.0%} false alarms (thresholds from validation folds only). Headline time: {head}.",
            f"Class balance chosen on validation folds: {info['chosen_balance']}.\n"]
    if stub:
        text.append("**STUB RUN: pipeline check only, do not report these numbers.**\n")
    text += ["## Models\n", md_table(table.round(3)), "\n## RF vs LR (paired bootstrap, chosen balance)\n",
             md_table(diffs.round(3)) if len(diffs) else "(none)",
             f"\nReliability diagram: reports/task02/reliability_{dataset}.png\n"]
    (OUT / f"comparison_{dataset}.md").write_text("\n".join(text), encoding="utf-8")
    info["minutes"] = round((time.time() - t0) / 60, 1)
    (OUT / f"run_info_{dataset}.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"Done in {info['minutes']} min. Table: {OUT / f'comparison_{dataset}.md'}")


def merge() -> None:
    """One comparison table per dataset with every model and rule whose file is in reports/predictions/."""
    files = sorted(PRED_DIR.glob("*.csv"))
    if not files:
        sys.exit("No prediction files in reports/predictions/.")
    allp = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for dataset, pred in allp.groupby("dataset"):
        key = primary_key(dataset)
        if "balance" in pred:
            # Keep one balance option per ML model: the one marked chosen in this script's run info.
            info_f = OUT / f"run_info_{dataset}.json"
            chosen = json.loads(info_f.read_text())["chosen_balance"] if info_f.exists() else {}
            keep = pred.balance.isna()
            for k, b in chosen.items():
                tier, m = k.split("/")
                keep |= (pred.tier == tier) & (pred.model == MODEL_NAMES[m]) & (pred.balance == b)
            keep |= ~pred.model.isin(MODEL_NAMES.values())
            pred = pred[keep]
        table = summarise_preds(pred.drop(columns=["balance"], errors="ignore"), dataset)
        rows = []
        for (tier, t), d in pred.groupby(["tier", "t"]):
            rules = [m for m in d.model.unique() if m.startswith(RULE_PREFIXES)]
            if rules:
                # Best rule by validation detection if the rule file provides it, else flagged below.
                if "val_detection" in d:
                    best = d[d.model.isin(rules)].groupby("model").val_detection.mean().idxmax()
                    how = "validation"
                else:
                    best = max(rules, key=lambda r: detection(d[d.model == r].score.to_numpy(),
                                                              d[d.model == r].y.to_numpy(), 0))
                    how = "NOT CHOSEN ON VALIDATION: add val_detection to the rule file"
                for m in d.model.unique():
                    if m not in rules:
                        r = paired(d, m, best, key, rng)
                        if r:
                            rows.append({"tier": tier, "t": t, "best_rule": best, "best_rule_chosen_by": how, **r})
        pd.DataFrame(rows).to_csv(OUT / f"combined_vs_rules_{dataset}.csv", index=False)
        table.to_csv(OUT / f"combined_{dataset}.csv", index=False)
        (OUT / f"combined_{dataset}.md").write_text(
            f"# All models and rules: {dataset}\n\n{md_table(table.round(3))}\n\n## Each model vs the best rule\n\n"
            + (md_table(pd.DataFrame(rows).round(3)) if rows else "(no rule files yet)") + "\n", encoding="utf-8")
        print(f"{dataset}: {pred.model.nunique()} models -> {OUT / f'combined_{dataset}.md'}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["robomimic", "armnetbench", "all"], default="robomimic")
    ap.add_argument("--trials", type=int, default=30, help="Optuna trials per model and fold (plan: 30)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 trials, headline time only")
    ap.add_argument("--times", type=float, nargs="*", help="extra prediction times besides the headline one")
    ap.add_argument("--balance", nargs="*", choices=BALANCES, default=BALANCES)
    ap.add_argument("--merge", action="store_true", help="build the combined table from reports/predictions/")
    a = ap.parse_args()
    if a.merge:
        merge()
    else:
        for ds in (["robomimic", "armnetbench"] if a.dataset == "all" else [a.dataset]):
            times = [] if a.quick else ([int(x) if float(x).is_integer() else x for x in a.times] if a.times else None)
            run(ds, 3 if a.quick else a.trials, times, a.balance)
