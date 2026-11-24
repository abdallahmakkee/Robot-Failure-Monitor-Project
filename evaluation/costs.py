"""Cost score and deployment bar, fixed in advance (Task 01, Rasha).

Every model, rule and adaptive monitor is scored with these functions, so nobody can pick a
different metric after seeing results. Numbers come from configs/costs_and_bar.json; the reasons
and sources are in reports/problem/problem_evidence.md.

Conventions
-----------
* Positive class = failure. ``y_true`` is 1 for an attempt that failed, 0 for a success.
* ``alarm`` is 1 if the monitor raised an alarm on that attempt (at the fixed prediction time,
  or at any time up to it for a running monitor).
* ``tracked`` is 1 if the monitor requested object tracking on that attempt.
* Detection rate (TPR) = caught failures / failures. False-alarm rate (FPR) = false alarms /
  successes. Both are independent of the failure rate, which is why cost and the deployment bar
  can be re-weighted to a realistic failure rate (5%, 10%, 20%) from data that is 60-82% failures.
* Costs are the extra cost of each event compared with the correct decision; a caught failure
  and a correct pass cost 0. Units: one false alarm.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "costs_and_bar.json"


# ----------------------------------------------------------------------------- config
@dataclass(frozen=True)
class Weights:
    missed_failure: float = 10.0
    false_alarm: float = 1.0
    tracking_request: float = 0.2


@dataclass(frozen=True)
class Cell:
    attempts_per_hour: float = 300.0
    failure_rate: float = 0.05
    shift_hours: float = 8.0
    reset_seconds: float = 90.0
    false_alarm_seconds: float = 11.0
    missed_failure_watch_seconds: float = 19.0


@dataclass(frozen=True)
class Bar:
    min_resets_prevented_per_shift: float = 12.0
    max_false_alarms_per_hour: float = 6.0


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    """Read the frozen config and return it with typed Weights, Cell and Bar objects added."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}  # noqa: E731
    cfg["weights"] = Weights(**strip(cfg["cost_weights"]))
    cfg["cell"] = Cell(**strip(cfg["reference_cell"]))
    bar = strip(cfg["deployment_bar"])
    cfg["bar"] = Bar(min_resets_prevented_per_shift=bar["min_resets_prevented_per_shift"],
                     max_false_alarms_per_hour=bar["max_false_alarms_per_hour"])
    return cfg


# ----------------------------------------------------------------------- basic rates
def _as01(a, name: str) -> np.ndarray:
    arr = np.asarray(a).astype(int).ravel()
    if not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return arr


def rates(y_true, alarm, tracked=None) -> dict:
    """Detection rate, false-alarm rate and tracking rates (per class) from per-attempt labels."""
    y = _as01(y_true, "y_true")
    a = _as01(alarm, "alarm")
    if len(y) != len(a):
        raise ValueError("y_true and alarm differ in length")
    t = np.zeros_like(y) if tracked is None else _as01(tracked, "tracked")
    if len(t) != len(y):
        raise ValueError("tracked differs in length")
    n_fail, n_ok = int(y.sum()), int((1 - y).sum())
    if n_fail == 0 or n_ok == 0:
        raise ValueError("need at least one failure and one success")
    return {
        "n_fail": n_fail,
        "n_success": n_ok,
        "caught": int((a & y).sum()),
        "missed": int(((1 - a) & y).sum()),
        "false_alarms": int((a & (1 - y)).sum()),
        "correct_passes": int(((1 - a) & (1 - y)).sum()),
        "tpr": float((a & y).sum() / n_fail),
        "fpr": float((a & (1 - y)).sum() / n_ok),
        "track_rate_fail": float((t & y).sum() / n_fail),
        "track_rate_success": float((t & (1 - y)).sum() / n_ok),
    }


# ------------------------------------------------------------------------ cost score
def expected_cost(tpr: float, fpr: float, failure_rate: float, weights: Weights = Weights(),
                  track_rate_fail: float = 0.0, track_rate_success: float = 0.0) -> float:
    """Expected cost per attempt at a given failure rate (units: one false alarm).

    cost = w_miss * pi * (1 - TPR) + w_fa * (1 - pi) * FPR + w_track * tracking share
    """
    for name, v in [("tpr", tpr), ("fpr", fpr), ("failure_rate", failure_rate),
                    ("track_rate_fail", track_rate_fail), ("track_rate_success", track_rate_success)]:
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {v}")
    pi = failure_rate
    tracking_share = pi * track_rate_fail + (1 - pi) * track_rate_success
    return (weights.missed_failure * pi * (1 - tpr)
            + weights.false_alarm * (1 - pi) * fpr
            + weights.tracking_request * tracking_share)


def no_monitor_cost(failure_rate: float, weights: Weights = Weights()) -> float:
    """Cost of running with no monitor: every failure is missed."""
    return expected_cost(0.0, 0.0, failure_rate, weights)


def cost_saving(tpr: float, fpr: float, failure_rate: float, weights: Weights = Weights(),
                track_rate_fail: float = 0.0, track_rate_success: float = 0.0) -> float:
    """Share of the no-monitor cost that the monitor removes (1 = all, 0 = none, < 0 = worse)."""
    base = no_monitor_cost(failure_rate, weights)
    return 1.0 - expected_cost(tpr, fpr, failure_rate, weights,
                               track_rate_fail, track_rate_success) / base


def cost_report(y_true, alarm, tracked=None, failure_rates=(0.05, 0.10, 0.20),
                weights: Weights = Weights()) -> list[dict]:
    """Cost per attempt and saving vs no monitor at each reference failure rate."""
    r = rates(y_true, alarm, tracked)
    out = []
    for pi in failure_rates:
        c = expected_cost(r["tpr"], r["fpr"], pi, weights, r["track_rate_fail"], r["track_rate_success"])
        out.append({"failure_rate": pi, "cost_per_attempt": c,
                    "no_monitor_cost": no_monitor_cost(pi, weights),
                    "saving_vs_no_monitor": 1 - c / no_monitor_cost(pi, weights)})
    return out


def bayes_alarm_threshold(weights: Weights = Weights()) -> float:
    """Calibrated risk above which an alarm lowers expected cost: w_fa / (w_fa + w_miss).

    With 10 : 1 this is 1/11 = 9.1%. It is a reference value; thresholds used in the report are
    still chosen on validation folds at the fixed false-alarm rates.
    """
    return weights.false_alarm / (weights.false_alarm + weights.missed_failure)


def sensitivity_table(tpr: float, fpr: float, failure_rate: float, missed_weights, tracking_weights,
                      track_rate_fail: float = 0.0, track_rate_success: float = 0.0) -> list[dict]:
    """Cost saving vs no monitor over a grid of weights (false alarm fixed at 1)."""
    rows = []
    for wm in missed_weights:
        for wt in tracking_weights:
            w = Weights(missed_failure=wm, false_alarm=1.0, tracking_request=wt)
            rows.append({"missed_failure": wm, "tracking_request": wt,
                         "cost_per_attempt": expected_cost(tpr, fpr, failure_rate, w,
                                                           track_rate_fail, track_rate_success),
                         "saving_vs_no_monitor": cost_saving(tpr, fpr, failure_rate, w,
                                                             track_rate_fail, track_rate_success)})
    return rows


# -------------------------------------------------------------------- deployment bar
def cell_outcomes(tpr: float, fpr: float, cell: Cell = Cell(), saved_share: float = 1.0) -> dict:
    """Turn a detection rate and a false-alarm rate into what an operator sees in one shift.

    saved_share = share of caught failures whose alarm came at least one abort time before the
    failure (measured in experiment E16; 1.0 until it is measured, which favours the monitor).
    """
    if not 0.0 <= saved_share <= 1.0:
        raise ValueError("saved_share must be in [0, 1]")
    attempts = cell.attempts_per_hour * cell.shift_hours
    failures = attempts * cell.failure_rate
    prevented = failures * tpr * saved_share
    fa_per_hour = cell.attempts_per_hour * (1 - cell.failure_rate) * fpr
    seconds_saved = prevented * (cell.reset_seconds + cell.missed_failure_watch_seconds)
    seconds_lost = fa_per_hour * cell.shift_hours * cell.false_alarm_seconds
    return {
        "attempts_per_shift": attempts,
        "failures_per_shift": failures,
        "resets_prevented_per_shift": prevented,
        "false_alarms_per_hour": fa_per_hour,
        "minutes_saved_per_shift": seconds_saved / 60,
        "minutes_lost_to_false_alarms_per_shift": seconds_lost / 60,
        "net_minutes_per_shift": (seconds_saved - seconds_lost) / 60,
    }


def bar_operating_point(cell: Cell = Cell(), bar: Bar = Bar(), saved_share: float = 1.0) -> dict:
    """The bar as an operating point: highest allowed false-alarm rate and lowest detection rate."""
    attempts = cell.attempts_per_hour * cell.shift_hours
    max_fpr = bar.max_false_alarms_per_hour / (cell.attempts_per_hour * (1 - cell.failure_rate))
    min_tpr = bar.min_resets_prevented_per_shift / (attempts * cell.failure_rate * saved_share)
    return {"max_false_alarm_rate": max_fpr, "min_detection_rate": min_tpr,
            "reachable": min_tpr <= 1.0}


def deployment_verdict(resets_prevented: float, false_alarms_per_hour: float, bar: Bar = Bar(),
                       resets_ci: tuple[float, float] | None = None,
                       false_alarms_ci: tuple[float, float] | None = None) -> str:
    """Three-way verdict, fixed in advance.

    * "clear pass": the lower 95% bound of resets prevented meets X and the upper bound of false
      alarms per hour meets Y.
    * "pass, not conclusive": the point estimates meet both, but an interval crosses the bar.
    * "fail": a point estimate misses the bar.
    """
    if (resets_prevented < bar.min_resets_prevented_per_shift
            or false_alarms_per_hour > bar.max_false_alarms_per_hour):
        return "fail"
    if resets_ci is None or false_alarms_ci is None:
        return "pass, not conclusive"
    if (resets_ci[0] >= bar.min_resets_prevented_per_shift
            and false_alarms_ci[1] <= bar.max_false_alarms_per_hour):
        return "clear pass"
    return "pass, not conclusive"


def bootstrap_bar(y_true, alarm, cell: Cell = Cell(), bar: Bar = Bar(), saved_share: float = 1.0,
                  resamples: int = 1000, seed: int = 490, confidence: float = 0.95) -> dict:
    """Resets prevented and false alarms per hour with bootstrap intervals (resampling attempts),
    plus the verdict. Resamples are stratified by outcome so every resample has both classes."""
    y = _as01(y_true, "y_true")
    a = _as01(alarm, "alarm")
    fail_idx, ok_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(fail_idx) == 0 or len(ok_idx) == 0:
        raise ValueError("need at least one failure and one success")
    rng = np.random.default_rng(seed)
    point = cell_outcomes(a[fail_idx].mean(), a[ok_idx].mean(), cell, saved_share)
    res, fa = np.empty(resamples), np.empty(resamples)
    for b in range(resamples):
        tpr = a[rng.choice(fail_idx, len(fail_idx))].mean()
        fpr = a[rng.choice(ok_idx, len(ok_idx))].mean()
        o = cell_outcomes(tpr, fpr, cell, saved_share)
        res[b], fa[b] = o["resets_prevented_per_shift"], o["false_alarms_per_hour"]
    lo, hi = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100
    res_ci = (float(np.percentile(res, lo)), float(np.percentile(res, hi)))
    fa_ci = (float(np.percentile(fa, lo)), float(np.percentile(fa, hi)))
    return {
        "resets_prevented_per_shift": point["resets_prevented_per_shift"],
        "resets_ci": res_ci,
        "false_alarms_per_hour": point["false_alarms_per_hour"],
        "false_alarms_ci": fa_ci,
        "verdict": deployment_verdict(point["resets_prevented_per_shift"],
                                      point["false_alarms_per_hour"], bar, res_ci, fa_ci),
    }
