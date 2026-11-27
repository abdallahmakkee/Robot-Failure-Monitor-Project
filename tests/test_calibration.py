"""Calibration must keep the raw-score order (found Nov 26: isotonic ties made task 03 alarm on 1.5% instead of 5%)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("task02_baselines", ROOT / "scripts" / "task02_baselines.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrated_risk_keeps_raw_order(method):
    rng = np.random.default_rng(0)
    s = rng.uniform(0.01, 0.99, 400)
    y = (rng.uniform(size=400) < s).astype(int)
    p = T.fit_calibrator(s, y, method)(np.sort(s))
    assert np.all(np.diff(p) > 0), "distinct raw scores must keep distinct, ordered risks"


def test_threshold_hits_the_target_false_alarm_rate_after_isotonic():
    rng = np.random.default_rng(1)
    s = rng.uniform(0.01, 0.99, 2000)
    y = (rng.uniform(size=2000) < s).astype(int)
    p = T.fit_calibrator(s, y, "isotonic")(s)
    thr = T.threshold_at(p, y, 0.05)
    assert abs((p[y == 0] > thr).mean() - 0.05) < 0.01


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrated_risk_stays_between_0_and_1(method):
    """Found by Abdallah, Nov 27: risks of 1.000001 made the shared checker (features.predictions) reject the file."""
    rng = np.random.default_rng(3)
    s = np.concatenate([rng.uniform(0, 1, 500), [0.0, 1.0]])
    y = (rng.uniform(size=502) < s).astype(int)
    y[-1] = 1
    p = T.fit_calibrator(s, y, method)(s)
    assert p.min() >= 0 and p.max() <= 1


def test_isotonic_moves_risk_by_at_most_one_millionth():
    rng = np.random.default_rng(2)
    s = rng.uniform(0.01, 0.99, 300)
    y = (rng.uniform(size=300) < s).astype(int)
    from sklearn.isotonic import IsotonicRegression
    plain = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y).predict(s)
    assert np.max(np.abs(T.fit_calibrator(s, y, "isotonic")(s) - plain)) <= 1e-6
