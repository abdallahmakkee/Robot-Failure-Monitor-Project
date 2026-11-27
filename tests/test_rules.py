"""Tests for the non-ML rules (Checklist task 03). Synthetic data only, so they run on a clean machine; the last
test checks the saved prediction files and is skipped when they are missing."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from features import build, predictions  # noqa: E402
from models import rules  # noqa: E402
from models.rules import RULES, Prefix, dtw_matrix, success_cdf, threshold_at  # noqa: E402


# ------------------------------------------------------------------ synthetic attempts
def can_prefix(n=80, steps=45, tier="full", seed=0):
    """Can-like attempts: successes open, close on the can around step 25 and lift; failures vary."""
    rng = np.random.default_rng(seed)
    ch = build.CAN_FULL if tier == "full" else build.CAN_CHEAP
    X = rng.normal(0, 0.002, size=(n, steps, len(ch)))
    y = np.array([i % 2 for i in range(n)])            # 1 = failure
    t = np.arange(steps)
    idx = {c: i for i, c in enumerate(ch)}
    for i in range(n):
        close = 25 + rng.integers(-4, 5) + (rng.integers(5, 20) if y[i] and i % 4 == 1 else 0)
        gap = np.where(t < 12, 0.04 + t * 0.003, np.where(t < close, 0.077, 0.05 if not (y[i] and i % 4 == 3) else 0.002))
        X[i, :, idx["gripper_qpos0"]] = gap / 2
        X[i, :, idx["gripper_qpos1"]] = -gap / 2
        lift = np.clip(t - close - 3, 0, None) * (0.006 if not y[i] else 0.001)
        X[i, :, idx["eef_pos2"]] += 1.0 - 0.1 * (t < close) * t / max(close, 1) + lift
        if tier == "full":
            X[i, :, idx["can_pos2"]] += 0.82 + lift
            X[i, :, idx["can_to_eef_dist"]] = np.abs(X[i, :, idx["can_to_eef_dist"]]) + np.maximum(0.15 - t * 0.005, 0.02 + 0.04 * y[i])
    P = Prefix("robomimic", tier, steps, 20, np.array([f"demo_{i}" for i in range(n)]), X, list(ch),
               np.full(n, "Can"))
    P.summaries = build.summarise(X, list(ch))
    return P, y


def real_prefix(n=90, steps=100, seed=1):
    rng = np.random.default_rng(seed)
    ch = build.REAL_CHEAP
    X = rng.normal(0, 1.0, size=(n, steps, len(ch)))
    y = np.array([int(i % 3 != 0) for i in range(n)])
    t = np.arange(steps)
    for i in range(n):
        close = 50 + rng.integers(-5, 6) + (30 if y[i] and i % 2 else 0)
        X[i, :, 5] += np.where(t < 20, 9, np.where(t < close, 30, 3 if not y[i] else 1))     # gripper
        X[i, :, 1] += -98 + np.clip(t - close, 0, None) * (1.5 if not y[i] else 0.2)           # shoulder lift
        X[i, :, 6:12] = X[i, :, 0:6] + rng.normal(0, 1 + y[i], size=(steps, 6))                 # commands
        X[i, :, 12:18] = X[i, :, 6:12] - X[i, :, 0:6]
    task = np.array(["ring" if i % 2 else "drops" for i in range(n)])
    P = Prefix("armnetbench", "cheap", steps, 20, np.arange(n), X, list(ch), task)
    P.summaries = build.summarise(X, list(ch))
    return P, y


def all_cases():
    out = []
    for tier in ("cheap", "full"):
        out += [(r, tier, "robomimic") for r in RULES if RULES[r].applies("robomimic", tier)]
    out += [(r, "cheap", "armnetbench") for r in RULES if RULES[r].applies("armnetbench", "cheap")]
    return out


def make(dataset, tier):
    P, y = can_prefix(tier=tier) if dataset == "robomimic" else real_prefix()
    zero = np.flatnonzero(y == 0)
    P.dtw = dtw_matrix(P.X[:, ::3, :4], zero)
    return P, y


# ------------------------------------------------------------------ thresholds
@pytest.mark.parametrize("fa", [0.02, 0.05, 0.1, 0.2])
def test_threshold_keeps_false_alarms_at_or_below_target(fa):
    rng = np.random.default_rng(0)
    for s in [rng.normal(size=200), rng.integers(0, 4, size=200).astype(float), np.r_[np.zeros(150), rng.normal(size=50)]]:
        thr = threshold_at(s, fa)
        assert (s > thr).mean() <= fa + 1e-12
        assert ((s > thr) == (s >= thr)).all()         # midway between values: both conventions agree


def test_threshold_uses_the_whole_budget_on_continuous_scores():
    s = np.random.default_rng(1).normal(size=1000)
    assert abs((s > threshold_at(s, 0.1)).mean() - 0.1) < 0.002


def test_tied_scores_cannot_alarm_beyond_budget():
    s = np.ones(50)                                     # e.g. R0: every running attempt is "not done"
    thr = threshold_at(s, 0.1)
    assert (s > thr).sum() == 0 and np.isfinite(thr)


def test_success_cdf():
    ref = np.array([1.0, 2.0, 2.0, 3.0])
    np.testing.assert_allclose(success_cdf(ref, np.array([0.0, 2.0, 5.0])), [0.0, 0.5, 1.0])


# ------------------------------------------------------------------ no leakage
@pytest.mark.parametrize("rid,tier,dataset", all_cases())
def test_fit_reads_training_rows_only(rid, tier, dataset):
    """Changing the readings and labels of the held-out rows does not change what the rule learns."""
    rule = RULES[rid]
    rule.fa = 0.1
    P, y = make(dataset, tier)
    tr = np.flatnonzero(np.arange(len(y)) % 4 < 2)      # both outcomes in training
    te = np.flatnonzero(np.arange(len(y)) % 4 >= 2)
    params = rule.grid_for(dataset)[-1]
    a = rule.score(rule.fit(P, tr, y[tr], params, dataset == "armnetbench"), P, tr)
    Q, _ = make(dataset, tier)
    Q.X[te] = Q.X[te][::-1] * 3 + 7                     # scramble the held-out rows
    Q.summaries = build.summarise(Q.X, Q.channels)
    Q.dtw = dtw_matrix(Q.X[:, ::3, :4], np.flatnonzero(y == 0))
    b = rule.score(rule.fit(Q, tr, y[tr], params, dataset == "armnetbench"), Q, tr)
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("rid,tier,dataset", [c for c in all_cases() if c[0] != "S1"])
def test_score_uses_each_attempts_own_readings(rid, tier, dataset):
    """An attempt's score does not change when another attempt's readings change."""
    rule = RULES[rid]
    rule.fa = 0.1
    P, y = make(dataset, tier)
    tr = np.arange(len(y))
    st = rule.fit(P, tr, y, rule.grid_for(dataset)[0], False)
    a = rule.score(st, P, tr)
    Q, _ = make(dataset, tier)
    Q.X[0] = Q.X[0] * 5 + 1
    Q.summaries = build.summarise(Q.X, Q.channels)
    b = rule.score(st, Q, tr)
    np.testing.assert_allclose(a[1:], b[1:])


@pytest.mark.parametrize("rid,tier,dataset", [c for c in all_cases() if c[0] != "S1"])
def test_scores_are_finite_and_one_per_attempt(rid, tier, dataset):
    rule = RULES[rid]
    rule.fa = 0.1
    P, y = make(dataset, tier)
    tr = np.arange(len(y))
    for params in rule.grid_for(dataset):
        s = rule.score(rule.fit(P, tr, y, params, dataset == "armnetbench"), P, tr)
        assert s.shape == (len(y),) and np.isfinite(s).all()


def test_s1_never_matches_an_attempt_with_itself():
    P, y = make("robomimic", "cheap")
    tr = np.arange(len(y))
    st = RULES["S1"].fit(P, tr, y, {}, False)
    s = RULES["S1"].score(st, P, tr)
    assert (s[y == 0] > 0).all()                        # a success's own distance (0) is never used


def test_s1_per_task_uses_same_task_references():
    P, y = make("armnetbench", "cheap")
    tr = np.arange(len(y))
    with_task = RULES["S1"].score(RULES["S1"].fit(P, tr, y, {}, True), P, tr)
    pooled = RULES["S1"].score(RULES["S1"].fit(P, tr, y, {}, False), P, tr)
    assert (with_task >= pooled - 1e-12).all()          # fewer references -> never closer


# ------------------------------------------------------------------ rule logic on clear cases
def test_r2_ranks_never_closed_above_closed():
    P, y = can_prefix(tier="cheap")
    s = RULES["R2"].cached(P, {"level": 0.065})
    tc = rules.closure_step(P, 0.065)
    assert (s[tc < 0].min() > s[tc >= 0].max()) if (tc < 0).any() and (tc >= 0).any() else True


def test_r0_cannot_separate_running_attempts():
    P, y = can_prefix()
    s = RULES["R0"].cached(P, {})
    assert np.ptp(s) == 0


def test_dtw_identical_series_is_zero_and_symmetric():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(5, 12, 2))
    D = dtw_matrix(Z, np.arange(5))
    np.testing.assert_allclose(np.diag(D), 0)
    np.testing.assert_allclose(D, D.T, atol=1e-12)


def test_dtw_allows_a_small_time_shift():
    t = np.linspace(0, 6, 40)
    a = np.sin(t)[None, :, None]
    b = np.sin(t - 0.3)[None, :, None]
    Z = np.concatenate([a, b])
    D = dtw_matrix(Z, np.arange(2))
    assert D[0, 1] < np.abs(a - b).mean()


# ------------------------------------------------------------------ saved files
PRED = predictions.PRED_DIR


@pytest.mark.skipif(not (PRED / "robomimic_R2.csv").exists(), reason="rule prediction files not generated")
def test_saved_rule_files_are_in_the_shared_format_and_dev_only():
    sp = {"robomimic": pd.read_csv(ROOT / "data" / "splits" / "robomimic_splits.csv").set_index("demo"),
          "armnetbench": pd.read_csv(ROOT / "data" / "splits" / "armnetbench_splits.csv").set_index("episode_index")}
    files = sorted(PRED.glob("*_R*.csv")) + sorted(PRED.glob("*_S1.csv")) + sorted(PRED.glob("*_T1.csv")) \
        + sorted((PRED / "rule_variants").glob("*.csv"))
    files = [f for f in files if f.stem.split(chr(95))[1][:1] in (chr(82), chr(83), chr(84))]  # Windows glob ignores case: *_R* also matched *_rf.csv
    assert files
    for f in files:
        df = predictions.read(f)
        assert "val_detection" in df
        for ds, d in df.groupby("dataset"):
            s = sp[ds]
            key = d.id if ds == "robomimic" else d.id.astype(int)
            assert (s.loc[key, "split"] == "dev").all(), f"{f.name}: non-development attempt"
            np.testing.assert_array_equal(1 - s.loc[key, "success"].to_numpy(), d.y.to_numpy())
