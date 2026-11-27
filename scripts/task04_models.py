"""Task 04 (Rasha): M4 one-class model and M5 sequence model, the last two steps of the ML ladder (E10).

Same protocol as Christia's M1/M2 (scripts/task02_baselines.py on christia/task02-baselines) so the ladder is fair:
    - development attempts only; at each prediction time, attempts that already ended are dropped (the same rows
      as task 02 and the rules: scripts/task03_rules.dev_prefix);
    - test fold = one held-out checkpoint (Can) or policy (real arm), fold_unseen; the real arm gets no task input;
    - 30 Optuna trials (TPE, seed from configs/costs_and_bar.json) per model, tier, time and test fold; each trial
      is scored by leave-one-group-out inside the training folds: mean over validation groups of detection at the
      primary false-alarm rate (Can 5%, real arm 10%), each group at its own threshold (task 02's val_score);
    - thresholds = quantiles of the pooled validation scores of successes (task 02's threshold_at; alarm when
      score > threshold); calibration Platt or isotonic, chosen by validation Brier score, fitted on validation
      scores only (task 02's choose_calibrator);
    - the model is refitted on all training folds with the best trial's settings and scores the test fold once.
Differences, on purpose:
    - M4 is fitted on training successes only (that is the model); its training failures only choose settings.
    - M5's class balance (none / class weights / undersampling, E8) is one of the 30 searched settings instead of
      three separate runs, so M5 gets no more tries than the others.

Inputs: M4 on build_features (summaries), M5 on load_prefix (raw first T steps); cheap and full on the Can,
cheap on the real arm. Writes reports/predictions/<dataset>_M4_oneclass.csv and <dataset>_M5_sequence.csv in the
shared format (with prob and val_detection), reports/task04/run_info_<dataset>_<models>.json.

Usage (project folder, virtual environment active):
    python scripts/task04_models.py                                   both models, both datasets
    python scripts/task04_models.py --dataset robomimic --models M4 --times 45 --trials 5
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from features import build, predictions  # noqa: E402
from task03_rules import FA_TARGETS, PRIMARY_FA, TIMES, dev_prefix  # noqa: E402

CFG = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))
SEED = CFG["bootstrap"]["seed"]
OUT = ROOT / "reports" / "task04"
MODELS = {"M4": "M4_oneclass", "M5": "M5_sequence"}


# ================================================================ task 02's tuning pieces (same definitions)
def threshold_at(scores, y, fa: float) -> float:
    return float(np.quantile(scores[y == 0], 1 - fa))


def detection(scores, y, thr) -> float:
    return float((scores[y == 1] > thr).mean()) if (y == 1).any() else float("nan")


def val_score(oof, y, g, ok, fa) -> float:
    dets = []
    for grp in np.unique(g[ok]):
        v = ok & (g == grp)
        if 0 < y[v].sum() < v.sum():
            dets.append(detection(oof[v], y[v], threshold_at(oof[v], y[v], fa)))
    return float(np.mean(dets)) if dets else 0.0


def _logit(s):
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return np.log(s / (1 - s))


def fit_calibrator(s, y, method, kind):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    if method == "platt":
        if kind == "prob":
            tf = _logit
        else:                                            # one-class distances: standardise, then a logistic
            mu, sd = float(np.mean(s)), float(np.std(s)) + 1e-12
            tf = lambda z: (np.asarray(z, dtype=float) - mu) / sd   # noqa: E731
        m = LogisticRegression(C=1e6, max_iter=1000).fit(tf(s)[:, None], y)
        return lambda z: m.predict_proba(tf(z)[:, None])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
    return lambda z: iso.predict(z) + 1e-6 * np.asarray(z, dtype=float) / (1 + np.abs(np.asarray(z, dtype=float)))


def choose_calibrator(s, y, g, kind):
    briers = {}
    for method in ("platt", "isotonic"):
        b = []
        for grp in np.unique(g):
            v = g == grp
            if y[~v].min() == y[~v].max():
                continue
            b.append(np.mean((fit_calibrator(s[~v], y[~v], method, kind)(s[v]) - y[v]) ** 2))
        briers[method] = np.mean(b) if b else np.inf
    method = min(briers, key=briers.get)
    return method, fit_calibrator(s, y, method, kind)


# ================================================================ models
def make(model: str, p: dict):
    if model == "M4":
        from models.oneclass import OneClass
        return OneClass(p)
    from models.sequence import Sequence
    return Sequence(p)


def suggest(model: str, trial, dataset: str) -> dict:
    if model == "M4":
        from models.oneclass import suggest as s4
        return s4(trial)
    from models.sequence import suggest as s5
    return s5(trial, dataset)


def inner_oof(model, p, X, y, g):
    """Leave-one-group-out scores inside the training groups (the validation folds)."""
    oof = np.full(len(y), np.nan)
    for grp in np.unique(g):
        val = g == grp
        if y[~val].min() == y[~val].max():
            continue
        oof[val] = make(model, p).fit(X[~val], y[~val]).score(X[val])
    return oof, np.isfinite(oof)


def one_fold(model, dataset, tier, t, test_grp, X, y, g, ids, trials):
    """Tune on the training folds, then score the held-out group once. Runs in a worker process."""
    import optuna

    if model == "M5":
        import torch
        torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    fa = PRIMARY_FA[dataset]
    te = g == test_grp
    Xtr, ytr, gtr = X[~te], y[~te], g[~te]
    cache = {}

    def objective(trial):
        p = suggest(model, trial, dataset)
        oof, ok = inner_oof(model, p, Xtr, ytr, gtr)
        cache[trial.number] = (p, oof, ok)
        return val_score(oof, ytr, gtr, ok, fa)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    p, oof, ok = cache[study.best_trial.number]
    vscore = float(study.best_value)
    s_val, y_val, g_val = oof[ok], ytr[ok], gtr[ok]
    thr = {k: threshold_at(s_val, y_val, f) for k, f in FA_TARGETS.items()}
    kind = "prob" if model == "M5" else "distance"
    cal_method, cal = choose_calibrator(s_val, y_val, g_val, kind)
    sc = make(model, p).fit(Xtr, ytr).score(X[te])
    df = pd.DataFrame({"dataset": dataset, "id": ids[te], "tier": tier, "t": t, "model": MODELS[model],
                       "fold": str(test_grp), "y": y[te], "score": sc, "prob": np.clip(cal(sc), 0, 1),
                       **{f"thr_{k}": v for k, v in thr.items()}, "val_detection": vscore})
    if model == "M5":
        df.insert(5, "balance", p["balance"])
    primary = f"fa{int(round(fa * 100)):02d}"
    note = {"model": MODELS[model], "tier": tier, "t": t, "test_group": str(test_grp), "params": p,
            "calibration": cal_method, "validation_detection": vscore, "thresholds": thr,
            "test_detection": detection(sc, y[te], thr[primary]),
            "test_false_alarms": float((sc[y[te] == 0] > thr[primary]).mean()) if (y[te] == 0).any() else None,
            "seconds": round(time.time() - t0, 1)}
    return df, note


# ================================================================ main loop
def run(dataset: str, models: list[str], times: list[int], trials: int, jobs: int) -> None:
    from joblib import Parallel, delayed

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for tier in build.TIERS[dataset]:
        for t in times:
            P, y, folds = dev_prefix(dataset, tier, t)
            g = folds["fold_unseen"].astype(str).to_numpy()
            feats = build.build_features(dataset, tier, P.steps).reindex(P.ids).to_numpy(dtype=float)
            assert np.isfinite(feats).all()
            print(f"{dataset} {tier} t={t}: {len(y)} attempts ({y.mean():.0%} failures)", flush=True)
            for m in models:
                X = feats if m == "M4" else P.X
                for grp in np.unique(g):
                    tasks.append((m, dataset, tier, t, grp, X, y, g, P.ids))
    print(f"{len(tasks)} fold jobs on {jobs} processes", flush=True)
    out = Parallel(n_jobs=jobs, verbose=5)(delayed(one_fold)(*tk, trials) for tk in tasks)
    info = {"dataset": dataset, "trials": trials, "seed": SEED, "primary_false_alarm_rate": PRIMARY_FA[dataset],
            "folds": [n for _, n in out]}
    for m in models:
        parts = [d for d, n in out if n["model"] == MODELS[m]]
        if parts:
            df = pd.concat(parts, ignore_index=True).sort_values(["tier", "t", "fold", "id"], kind="stable")
            predictions.write(df, dataset, MODELS[m])
    info["minutes"] = round((time.time() - t0) / 60, 1)
    (OUT / f"run_info_{dataset}_{'_'.join(models)}.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    for n in info["folds"]:
        print(f"  {n['model']:12s} {n['tier']:5s} t={n['t']:<3} test={n['test_group']:9s} "
              f"val {n['validation_detection']:.2f}  test det {n['test_detection']:.2f} "
              f"fa {n['test_false_alarms'] if n['test_false_alarms'] is None else round(n['test_false_alarms'], 2)}"
              f"  {n['params'].get('method') or n['params'].get('arch')}  ({n['seconds']:.0f} s)")
    print(f"done in {info['minutes']} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["robomimic", "armnetbench", "all"], default="all")
    ap.add_argument("--models", nargs="*", choices=list(MODELS), default=list(MODELS))
    ap.add_argument("--times", nargs="*", type=int)
    ap.add_argument("--trials", type=int, default=30, help="Optuna trials per model, tier, time and fold (plan: 30)")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    for ds in (["robomimic", "armnetbench"] if a.dataset == "all" else [a.dataset]):
        run(ds, a.models, a.times or TIMES[ds], a.trials, a.jobs)
