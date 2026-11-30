"""Tests for the API (serving/api.py) and the monitor's features (serving/monitor.py).

The API tests use a small stand-in monitor, so they need no trained model and no data. The feature test checks,
on real data, that the API builds exactly the features the experiments used.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving import api
from serving.monitor import CHECKS, INPUTS, Monitor, featurize, to_channels

ROOT = Path(__file__).resolve().parents[1]


class MeanModel:
    """Stand-in classifier: risk grows with the mean of the features."""

    def predict_proba(self, F):
        p = 1 / (1 + np.exp(-np.nan_to_num(F).mean(1)))
        return np.column_stack([1 - p, p])


@pytest.fixture
def client():
    api.MONITORS.clear()
    api.SESSIONS.clear()
    for ds in CHECKS:
        api.MONITORS[ds] = Monitor(ds, {k: MeanModel() for k in CHECKS[ds]}, {k: 0.5 for k in CHECKS[ds]},
                                   {"model": "stand-in"})
    yield TestClient(api.app)
    api.MONITORS.clear()
    api.SESSIONS.clear()


def readings(ds, n, level=0.0, seed=0):
    return (np.random.default_rng(seed).normal(level, 0.1, (n, len(INPUTS[ds])))).tolist()


def test_health_lists_inputs_and_checks(client):
    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert h["datasets"]["armnetbench"]["inputs"] == INPUTS["armnetbench"]
    assert h["datasets"]["armnetbench"]["check_steps"] == [40, 80, 100, 120, 160]
    assert h["datasets"]["robomimic"]["check_steps"] == [15, 30, 45, 60]


@pytest.mark.parametrize("ds", list(CHECKS))
def test_step_by_step_matches_predict(client, ds):
    """Sending steps one at a time must give the same results as sending the whole prefix."""
    rows = readings(ds, max(CHECKS[ds].values()))
    sid = client.post("/session", json={"dataset": ds}).json()["session_id"]
    checked = [client.post(f"/session/{sid}/step", json={"readings": r}).json() for r in rows]
    from_steps = [c["latest_check"] for c in checked if c["checked_now"]]
    whole = client.post("/predict", json={"dataset": ds, "readings": rows}).json()["checks"]
    assert len(from_steps) == len(CHECKS[ds]) == len(whole)
    for a, b in zip(from_steps, whole):
        assert a["check"] == b["check"] and a["risk"] == pytest.approx(b["risk"])


def test_checks_only_at_check_steps(client):
    sid = client.post("/session", json={"dataset": "armnetbench"}).json()["session_id"]
    seen = [client.post(f"/session/{sid}/step", json={"readings": r}).json()["checked_now"]
            for r in readings("armnetbench", 100)]
    assert [i + 1 for i, c in enumerate(seen) if c] == [40, 80, 100]


def test_alarm_stays_on_once_fired(client):
    sid = client.post("/session", json={"dataset": "robomimic"}).json()["session_id"]
    for r in readings("robomimic", 15, level=5.0):                  # high readings -> risk above 0.5
        last = client.post(f"/session/{sid}/step", json={"readings": r}).json()
    assert last["alarm"] and last["first_alarm"]["check"] == 15
    for r in readings("robomimic", 15, level=-5.0):                 # later low risk does not clear it
        last = client.post(f"/session/{sid}/step", json={"readings": r}).json()
    assert last["alarm"] and last["latest_check"]["alarm"] is False


def test_future_steps_do_not_change_an_earlier_check(client):
    """No leakage: the check at 40 steps reads only the first 40 steps."""
    rows = readings("armnetbench", 160)
    a = client.post("/predict", json={"dataset": "armnetbench", "readings": rows}).json()["checks"][0]
    rows2 = rows[:40] + readings("armnetbench", 120, level=9.0, seed=1)
    b = client.post("/predict", json={"dataset": "armnetbench", "readings": rows2}).json()["checks"][0]
    assert a["check"] == b["check"] == 2 and a["risk"] == pytest.approx(b["risk"])


def test_bad_requests_are_refused(client):
    assert client.post("/session/nope/step", json={"readings": [0.0] * 12}).status_code == 404
    sid = client.post("/session", json={"dataset": "armnetbench"}).json()["session_id"]
    assert client.post(f"/session/{sid}/step", json={"readings": [0.0] * 5}).status_code == 422
    assert client.post("/session", json={"dataset": "mars"}).status_code == 422
    short = client.post("/predict", json={"dataset": "armnetbench", "readings": readings("armnetbench", 10)}).json()
    assert short["checks"] == [] and "40 steps" in short["note"]
    assert client.delete(f"/session/{sid}").status_code == 200
    assert client.get(f"/session/{sid}").status_code == 404


def test_sensor_dropout_is_refused_and_the_session_recovers(client):
    """A lost reading mid-attempt (null in JSON) is refused with the reading's position, nothing is stored, and the
    attempt goes on: holding the last good reading, the check comes at the same step as without the dropout."""
    rows = readings("armnetbench", 45)
    sid = client.post("/session", json={"dataset": "armnetbench"}).json()["session_id"]
    for row in rows[:20]:
        client.post(f"/session/{sid}/step", json={"readings": row})
    bad = list(rows[20])
    bad[2] = None
    r = client.post(f"/session/{sid}/step", json={"readings": bad})
    assert r.status_code == 422 and r.json()["detail"][0]["loc"] == ["body", "readings", 2]
    assert client.get(f"/session/{sid}").json()["steps"] == 20                  # nothing stored
    for row in [rows[19]] + rows[21:40]:                                          # hold the last value, then go on
        out = client.post(f"/session/{sid}/step", json={"readings": row}).json()
    assert out["step"] == 40 and out["checked_now"] and out["latest_check"]["time_s"] == 2.0


@pytest.mark.skipif(not (ROOT / "models" / "final_armnetbench_cheap.joblib").exists(), reason="no frozen model")
def test_reviewer_cases_give_the_recorded_lockbox_answers():
    """examples/real_arm_cases.json (lockbox attempts) through the real API with the frozen model: same risk and alarm
    as recorded in the one lockbox run. Needs no dataset (scripts/try_one_case.py runs the same check)."""
    import json

    api.MONITORS.clear()
    api.SESSIONS.clear()
    c = TestClient(api.app)
    for case in json.loads((ROOT / "examples" / "real_arm_cases.json").read_text(encoding="utf-8"))["cases"]:
        sid = c.post("/session", json={"dataset": "armnetbench"}).json()["session_id"]
        for row in case["readings"]:
            out = c.post(f"/session/{sid}/step", json={"readings": row}).json()
        chk = out["latest_check"]
        assert out["step"] == 100 and chk["time_s"] == 5.0
        assert chk["risk"] == pytest.approx(case["expected"]["ml_risk"], abs=1e-6)
        assert chk["alarm"] == case["expected"]["ml_alarm"]
    api.MONITORS.clear()
    api.SESSIONS.clear()


def test_session_uses_the_monitors_own_check_times(client):
    """A frozen model has one check time (5 s = 100 steps); the session must check only there."""
    m = api.MONITORS["armnetbench"]
    api.MONITORS["armnetbench"] = Monitor("armnetbench", {5: MeanModel()}, {5: 0.5}, {"model": "frozen stand-in"},
                                          checks={5: 100})
    sid = client.post("/session", json={"dataset": "armnetbench"}).json()["session_id"]
    seen = [client.post(f"/session/{sid}/step", json={"readings": r}).json()["checked_now"]
            for r in readings("armnetbench", 160)]
    assert [i + 1 for i, c in enumerate(seen) if c] == [100]
    api.MONITORS["armnetbench"] = m


FROZEN_ENTRY = None
if (ROOT / "configs/frozen_model.json").exists():
    import json
    FROZEN_ENTRY = json.loads((ROOT / "configs/frozen_model.json").read_text()).get("models", {}).get("armnetbench/cheap")


@pytest.mark.skipif(not FROZEN_ENTRY or "file" not in FROZEN_ENTRY, reason="real-arm model not frozen yet")
def test_frozen_model_is_served_and_checked(tmp_path, monkeypatch):
    from serving import monitor as sm

    m = sm.load_monitor("armnetbench")
    assert m.info["frozen"] and m.info["model"] == "M3_gbt_grip" and m.check_steps == {5: 100}
    r = m.check(np.zeros((100, 12)), 5)
    assert 0 <= r["probability"] <= 1 and r["threshold"] == FROZEN_ENTRY["thresholds"]["fa10"]
    # a file that does not match the recorded SHA-256 is refused
    bad = tmp_path / "frozen_model.json"
    bad.write_text(json.dumps({"models": {"armnetbench/cheap": {**FROZEN_ENTRY, "sha256": "0" * 64}}}))
    monkeypatch.setattr(sm, "FROZEN", bad)
    with pytest.raises(RuntimeError, match="SHA-256"):
        sm.load_monitor("armnetbench")


@pytest.mark.skipif(not FROZEN_ENTRY or "file" not in FROZEN_ENTRY
                    or not (ROOT / "data/raw/armnetbench/data").exists(), reason="frozen model or real-arm data missing")
def test_frozen_model_scores_like_the_experiment_pipeline():
    """API score of an attempt (raw readings in) == the frozen model on the experiment's feature rows."""
    import sys
    import joblib
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from features.build import build_features, load_prefix
    from task07_gbt import gripper_features
    from serving.monitor import load_monitor

    ids, X, _ = load_prefix("armnetbench", "cheap", 100)
    m = load_monitor("armnetbench")
    api_scores = [m.score(X[i, :, :12], 5) for i in range(20)]
    F = np.hstack([build_features("armnetbench", "cheap", 100).loc[ids[:20]].to_numpy(),
                   gripper_features(100, pd.Series(ids[:20]))])
    exp_scores = joblib.load(ROOT / FROZEN_ENTRY["file"])["model"].predict_proba(F)[:, 1]
    np.testing.assert_allclose(api_scores, exp_scores, rtol=1e-9, atol=1e-12)


@pytest.mark.skipif(not (ROOT / "data/raw/armnetbench/data").exists(), reason="real-arm data not downloaded")
def test_api_features_equal_experiment_features():
    """The API must score an attempt with exactly the features the evaluation used (shared summaries + E21)."""
    import sys
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from features.build import build_features, load_prefix
    from task07_gbt import gripper_features

    steps = 100
    ids, X, ch = load_prefix("armnetbench", "cheap", steps)
    raw = X[:25, :, :12]                                  # what a caller sends: positions and commands
    F_api = featurize("armnetbench", *to_channels("armnetbench", raw))
    F_exp = np.hstack([build_features("armnetbench", "cheap", steps).loc[ids[:25]].to_numpy(),
                       gripper_features(steps, pd.Series(ids[:25]))])
    np.testing.assert_allclose(F_api, F_exp, rtol=1e-9, atol=1e-9)
