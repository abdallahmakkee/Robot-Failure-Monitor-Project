"""Tests for M4 (one-class) and M5 (sequence), Checklist task 04. Synthetic data, so they run on a clean machine;
the last test checks the saved prediction files and is skipped when they are missing."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import task04_models as T  # noqa: E402
from features import predictions  # noqa: E402
from models.oneclass import OneClass  # noqa: E402

torch = pytest.importorskip("torch")
from models.sequence import Sequence  # noqa: E402

M4_PARAMS = [{"method": "iforest", "n_estimators": 100, "max_samples": 64, "max_features": 0.6},
             {"method": "knn", "pca": 0.9, "k": 5}, {"method": "mahalanobis", "pca": 0}]
M5_PARAMS = [{"arch": a, "stride": 2, "hidden": 16, "dropout": 0.1, "lr": 3e-3, "weight_decay": 1e-4,
              "epochs": 5, "balance": b, "kernel": 3} for a, b in [("cnn", "none"), ("gru", "weights"),
                                                                  ("cnn", "undersample")]]


def data(n=120, steps=20, c=4, seed=0):
    """Failures drift away on channel 0 after step 10; three groups of 40."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, steps, c))
    y = (np.arange(n) % 3 == 0).astype(int)
    X[y == 1, 10:, 0] += 2.0
    g = np.repeat(np.array(["a", "b", "c"]), n // 3)
    return X, y, g


def summ(X):
    return np.concatenate([X[:, -1], X.mean(1), X.std(1), X.min(1), X.max(1)], axis=1)


@pytest.mark.parametrize("p", M4_PARAMS)
def test_m4_fits_on_successes_only(p):
    X, y, _ = data()
    F = summ(X)
    a = OneClass(p).fit(F, y).score(F)
    G = F.copy()
    G[y == 1] = G[y == 1][::-1] * 3 + 5                  # change every training failure
    b = OneClass(p).fit(G, y).score(F)
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("p", M4_PARAMS)
def test_m4_separates_drifting_failures(p):
    X, y, _ = data()
    F = summ(X)
    s = OneClass(p).fit(F[:60], y[:60]).score(F[60:])
    assert s[y[60:] == 1].mean() > s[y[60:] == 0].mean()


@pytest.mark.parametrize("p", M5_PARAMS)
def test_m5_learns_and_is_repeatable(p):
    X, y, _ = data()
    p = {**p, "epochs": 30}
    a = Sequence(p).fit(X[:80], y[:80]).score(X[80:])
    b = Sequence(p).fit(X[:80], y[:80]).score(X[80:])
    np.testing.assert_allclose(a, b, atol=1e-6)
    assert a[y[80:] == 1].mean() > a[y[80:] == 0].mean()


@pytest.mark.parametrize("model,p", [("M4", q) for q in M4_PARAMS] + [("M5", q) for q in M5_PARAMS])
def test_score_uses_each_attempts_own_readings(model, p):
    X, y, _ = data()
    Xin = summ(X) if model == "M4" else X
    m = T.make(model, p).fit(Xin, y)
    a = m.score(Xin)
    Q = Xin.copy()
    Q[0] = Q[0] * 5 + 1
    b = m.score(Q)
    np.testing.assert_allclose(a[1:], b[1:], atol=1e-6)
    assert np.isfinite(a).all() and a.shape == (len(y),)


@pytest.mark.parametrize("model", ["M4", "M5"])
def test_held_out_fold_never_shapes_tuning_or_thresholds(model):
    """Scrambling the held-out group's readings and labels leaves settings, thresholds and calibration unchanged."""
    X, y, g = data()
    Xin = summ(X) if model == "M4" else X
    ids = np.arange(len(y))
    df1, n1 = T.one_fold(model, "robomimic", "cheap", 45, "c", Xin, y, g, ids, 2)
    Q, yq = Xin.copy(), y.copy()
    te = g == "c"
    Q[te] = Q[te][::-1] * 2 - 1
    yq[te] = 1 - yq[te]
    df2, n2 = T.one_fold(model, "robomimic", "cheap", 45, "c", Q, yq, g, ids, 2)
    assert n1["params"] == n2["params"] and n1["calibration"] == n2["calibration"]
    assert n1["thresholds"] == n2["thresholds"] and n1["validation_detection"] == n2["validation_detection"]
    assert set(df1.id) == set(ids[te])


def test_thresholds_and_calibration_match_task02_definitions():
    rng = np.random.default_rng(2)
    s, y = rng.normal(size=500), (rng.random(500) < 0.4).astype(int)
    thr = T.threshold_at(s, y, 0.05)
    assert abs((s[y == 0] > thr).mean() - 0.05) < 0.01
    g = np.repeat(["a", "b"], 250)
    for kind in ("distance", "prob"):
        z = s if kind == "distance" else 1 / (1 + np.exp(-s))
        _, cal = T.choose_calibrator(z, y, g, kind)
        p = cal(np.sort(z))
        assert ((p >= 0) & (p <= 1 + 1e-6)).all() and (np.diff(p) >= -1e-12).all()   # risks, same order


PRED = predictions.PRED_DIR


@pytest.mark.skipif(not (PRED / "robomimic_M4_oneclass.csv").exists(), reason="task 04 files not generated")
def test_saved_files_shared_format_dev_only_and_same_rows_as_rules():
    sp = {"robomimic": pd.read_csv(ROOT / "data" / "splits" / "robomimic_splits.csv").set_index("demo"),
          "armnetbench": pd.read_csv(ROOT / "data" / "splits" / "armnetbench_splits.csv").set_index("episode_index")}
    for f in sorted(PRED.glob("*_M4_*.csv")) + sorted(PRED.glob("*_M5_*.csv")):
        df = predictions.read(f)
        assert {"prob", "val_detection"} <= set(df.columns)
        ds = df.dataset.iloc[0]
        key = df.id if ds == "robomimic" else df.id.astype(int)
        assert (sp[ds].loc[key, "split"] == "dev").all()
        np.testing.assert_array_equal(1 - sp[ds].loc[key, "success"].to_numpy(), df.y.to_numpy())
        rule = PRED / f"{ds}_R1.csv"
        if rule.exists():                               # the ML models and the rules score the same attempts
            r = predictions.read(rule)
            for (tier, t), d in df.groupby(["tier", "t"]):
                assert set(d.id.astype(str)) == set(r[(r.tier == tier) & (r.t == t)].id.astype(str))
