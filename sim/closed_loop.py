"""E3 closed loop (analysis plan, dated note of Nov 27): monitors re-fitted on our own policy, then stop-and-retry.

Two steps, both from recordings made with sim/record_attempts.sh (our BC-RNN policy, epoch 350):

    python sim/closed_loop.py fit      training attempts (seeds 1000-1999) -> experiments/results/closed_loop/monitors.joblib
    python sim/closed_loop.py run      fresh attempts (seeds 2000 onward)   -> reports/closed_loop/ (tables, RESULT.md)

Monitors (all at 5% false alarms on the training successes, the simulator's operating point):
    ML   GBT, cheap sensors, same features as the evaluation (serving.monitor.featurize), task 07 settings;
         threshold from 5-fold out-of-fold scores of the training successes.
    R11  Rasha's best simulator cheap rule (command jitter); its setting and direction chosen by 5-fold
         cross-validation on the training attempts, threshold set the same way.
    R0   Timeout: stop an attempt that is not done by the step that 95% of training successes are done by.
    none No monitor.
Check times: 2.25 s (step 45, primary), 3 s and 4 s (steps 60 and 80, secondary). A monitor only watches; when it
alarms the attempt is stopped and the next fresh attempt starts. So each recorded fresh attempt serves every setup:
the setup's outcome is the recording cut at its alarm moment (identical to running the loop live, without running
every attempt four times).

Time accounting (configs/costs_and_bar.json, reference cell): an attempt takes its steps / 20 Hz; a success ends at
its first success step; a failure with no alarm runs to the 400-step horizon and then needs a manual reset
(reset_seconds); a stopped attempt costs its time so far plus ABORT_SECONDS for the arm to return home, and no reset.
Outcome: successful picks per hour, with a bootstrap 95% interval over attempts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from features.build import CAN_CHEAP  # noqa: E402
from serving.monitor import featurize  # noqa: E402

DATA = ROOT / "experiments" / "results" / "closed_loop"
OUT = ROOT / "reports" / "closed_loop"
HZ, HORIZON, FA = 20, 400, 0.05
CHECKS = {"2.25 s": 45, "3 s": 60, "4 s": 80}          # primary first
PRIMARY = "2.25 s"
ABORT_SECONDS = 2.0                                     # arm returns home after a stop (sensitivity reported)
CFG = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))
RESET_SECONDS = CFG["reference_cell"]["reset_seconds"]
SEED = CFG["bootstrap"]["seed"]


# ============================================================================ data
def load(pattern: str) -> dict:
    """Recorded attempts -> readings (n x HORIZON x 26, NaN after the attempt ends), first success step, length."""
    R, first, length, names = [], [], [], []
    for f in sorted(DATA.glob(pattern)):
        with h5py.File(f, "r") as h:
            for k in sorted(h["data"], key=lambda s: int(s.split("_")[1])):
                g, o = h["data"][k], h["data"][k]["obs"]
                x = np.concatenate([o["robot0_eef_pos"][()], o["robot0_gripper_qpos"][()], o["robot0_joint_pos"][()],
                                    o["robot0_joint_vel"][()], g["actions"][()]], axis=1)
                full = np.full((HORIZON, x.shape[1]), np.nan)
                full[:len(x)] = x
                r = g["rewards"][()]
                R.append(full); length.append(len(x)); names.append(f"{f.stem}/{k}")
                first.append(int(np.argmax(r > 0)) if r.max() > 0 else -1)
    first = np.array(first)
    return {"R": np.array(R), "first": first, "length": np.array(length), "fail": (first < 0).astype(int),
            "ids": np.array(names)}


def running_at(d: dict, steps: int) -> np.ndarray:
    """Attempts still going at `steps` (not yet succeeded); only these can be checked."""
    return (d["first"] < 0) | (d["first"] >= steps)


# ============================================================================ monitors
def _oof_threshold(score_fn, X, y, folds=5) -> tuple[float, np.ndarray]:
    """Out-of-fold scores, and the threshold at FA false alarms on the successes' out-of-fold scores."""
    rng = np.random.default_rng(SEED)
    fold = rng.permutation(len(y)) % folds
    oof = np.empty(len(y))
    for k in range(folds):
        oof[fold == k] = score_fn(fold != k, fold == k)
    return float(np.quantile(oof[y == 0], 1 - FA)), oof


def fit() -> None:
    import task07_gbt  # noqa: F401  (registers "gbt" in the task 02 pipeline)
    import task02_baselines as tb
    from models.rules import Prefix, RULES

    d = load("train_s*.hdf5")
    print(f"training attempts: {len(d['fail'])}, failures: {d['fail'].sum()} ({d['fail'].mean():.1%})")
    tuned = json.loads((ROOT / "reports/task07/run_info_robomimic.json").read_text())["shap"]["cheap"]
    monitors, report = {"ml": {}, "R11": {}}, []
    for label, T in CHECKS.items():
        keep = running_at(d, T)
        X, y = d["R"][keep, :T], d["fail"][keep]
        # ML: same features as the evaluation and the API
        F = featurize("robomimic", X, list(CAN_CHEAP))
        thr, oof = _oof_threshold(lambda tr, te: tb.fit("gbt", tuned["params"], F[tr], y[tr], tuned["balance"])
                                  .predict_proba(F[te])[:, 1], F, y)
        monitors["ml"][label] = {"model": tb.fit("gbt", tuned["params"], F, y, tuned["balance"]), "threshold": thr}
        report.append({"monitor": "ML (GBT)", "check": label, "n": len(y), "failures": int(y.sum()),
                       "cv_detection": float((oof[y == 1] > thr).mean()), "cv_false_alarms": float((oof[y == 0] > thr).mean())})
        # R11: Rasha's rule, setting and direction chosen by cross-validation on the same attempts
        rule = RULES["R11"]
        P = Prefix("robomimic", "cheap", T, HZ, np.arange(len(y)), X, list(CAN_CHEAP), np.array(["can"] * len(y)))
        best = None
        for params in rule.grid_for("robomimic"):
            def score_fn(tr, te, params=params):
                st = rule.fit(P, np.flatnonzero(tr), y[tr], params, False)
                return rule.score(st, P, np.flatnonzero(te))
            t_, o_ = _oof_threshold(score_fn, X, y)
            det = (o_[y == 1] > t_).mean()
            if best is None or det > best[0]:
                best = (det, params, t_, o_)
        det, params, _, o_ = best
        state = rule.fit(P, np.arange(len(y)), y, params, False)
        s_all = rule.score(state, P, np.arange(len(y)))
        thr_r = float(np.quantile(s_all[y == 0], 1 - FA))
        monitors["R11"][label] = {"state": state, "threshold": thr_r}
        report.append({"monitor": "R11 (rule)", "check": label, "n": len(y), "failures": int(y.sum()),
                       "cv_detection": float(det), "cv_false_alarms": float((o_[y == 0] > best[2]).mean()),
                       "setting": json.dumps(params)})
    succ = d["first"][d["first"] >= 0]
    monitors["R0_step"] = int(np.quantile(succ, 1 - FA))
    monitors["info"] = {"training_attempts": len(d["fail"]), "training_failures": int(d["fail"].sum()),
                        "gbt": tuned, "fa": FA}
    joblib.dump(monitors, DATA / "monitors.joblib")
    OUT.mkdir(parents=True, exist_ok=True)
    rep = pd.DataFrame(report)
    rep.to_csv(OUT / "fit_crossval.csv", index=False)
    print(rep.round(3).to_string(index=False))
    print(f"R0 timeout: stop if not done by step {monitors['R0_step']} ({monitors['R0_step'] / HZ:.1f} s)")


# ============================================================================ loop
def alarm_steps(m: dict, d: dict, label: str) -> dict:
    """For each setup, the step at which it would stop each attempt (np.inf = never)."""
    from models.rules import Prefix, RULES

    n = len(d["fail"])
    out = {"none": np.full(n, np.inf), "R0": np.where(running_at(d, m["R0_step"]), m["R0_step"], np.inf)}
    T = CHECKS[label]
    keep = np.flatnonzero(running_at(d, T) & (d["length"] >= T))
    X = d["R"][keep, :T]
    s_ml = m["ml"][label]["model"].predict_proba(featurize("robomimic", X, list(CAN_CHEAP)))[:, 1]
    P = Prefix("robomimic", "cheap", T, HZ, np.arange(len(keep)), X, list(CAN_CHEAP), np.array(["can"] * len(keep)))
    s_r = RULES["R11"].score(m["R11"][label]["state"], P, np.arange(len(keep)))
    for name, s, thr in (("ML", s_ml, m["ml"][label]["threshold"]), ("R11", s_r, m["R11"][label]["threshold"])):
        a = np.full(n, np.inf)
        a[keep[s > thr]] = T
        out[name] = a
    return out


def outcomes(d: dict, stop: np.ndarray, abort_s: float) -> pd.DataFrame:
    succ = d["first"] >= 0
    stopped = stop < np.where(succ, d["first"], HORIZON)
    picked = succ & ~stopped
    seconds = np.where(stopped, stop / HZ + abort_s,
                       np.where(succ, (d["first"] + 1) / HZ, HORIZON / HZ + RESET_SECONDS))
    return pd.DataFrame({"picked": picked, "stopped": stopped, "seconds": seconds,
                         "caught": stopped & ~succ, "needless": stopped & succ, "missed": ~succ & ~stopped})


def per_hour(o: pd.DataFrame, idx=None) -> float:
    o = o if idx is None else o.iloc[idx]
    return 3600 * o.picked.sum() / o.seconds.sum()


def run() -> None:
    m = joblib.load(DATA / "monitors.joblib")
    d = load("test_s*.hdf5")
    n = len(d["fail"])
    print(f"fresh attempts: {n}, failures: {d['fail'].sum()} ({d['fail'].mean():.1%})")
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, n, n) for _ in range(CFG["bootstrap"]["resamples"])]
    rows, sens = [], []
    for label in CHECKS:
        stops = alarm_steps(m, d, label)
        for setup in ("none", "R0", "R11", "ML"):
            if label != PRIMARY and setup in ("none", "R0"):
                continue
            o = outcomes(d, stops[setup], ABORT_SECONDS)
            ph = [per_hour(o, b) for b in boots]
            rows.append({"check": label if setup not in ("none", "R0") else "-", "setup": setup,
                         "picks_per_hour": per_hour(o), "ci_low": np.percentile(ph, 2.5), "ci_high": np.percentile(ph, 97.5),
                         "failures_caught": int(o.caught.sum()), "failures_missed": int(o.missed.sum()),
                         "needless_stops": int(o.needless.sum()), "manual_resets": int(o.missed.sum()),
                         "hours": o.seconds.sum() / 3600})
            for a in (0.0, 2.0, 5.0):
                sens.append({"check": label, "setup": setup, "abort_seconds": a,
                             "picks_per_hour": per_hour(outcomes(d, stops[setup], a))})
        # paired differences against each baseline, same attempts
        base = {s: outcomes(d, stops[s], ABORT_SECONDS) for s in ("none", "R0", "R11", "ML")}
        for other in ("none", "R0", "R11"):
            diff = [per_hour(base["ML"], b) - per_hour(base[other], b) for b in boots]
            rows.append({"check": label, "setup": f"ML minus {other}",
                         "picks_per_hour": per_hour(base["ML"]) - per_hour(base[other]),
                         "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5)})
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "picks_per_hour.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "abort_time_sensitivity.csv", index=False)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    {"fit": fit, "run": run}[sys.argv[1]]()
