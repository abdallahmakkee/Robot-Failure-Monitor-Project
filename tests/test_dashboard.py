"""Tests for the dashboard (task 07): its data layer and the player page. The made-up attempt and the page need no
data; the rest is skipped when the real-arm data or the API's model file is missing."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")
from dashboard import data as D  # noqa: E402

HAVE_REAL = (ROOT / "data" / "raw" / "armnetbench" / "meta").exists() and \
    (ROOT / "data" / "splits" / "armnetbench_splits.csv").exists()
HAVE_MODEL = (ROOT / "serving" / "artifacts" / "armnetbench.joblib").exists() or \
    (ROOT / "models" / "final_armnetbench_cheap.joblib").exists()       # the frozen model (serving.monitor.load_frozen)


def player(name: str = "player_html"):
    """Import one of the page's functions without running the Streamlit page."""
    src = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    body = src[src.index("def player_html"):src.index("# ================================================================ page")]
    ns = {"base64": __import__("base64"), "json": json}
    exec("from __future__ import annotations\n" + body, ns)   # noqa: S102
    return ns[name]


def test_made_up_attempt_is_consistent():
    m = D.made_up()
    assert [c["t"] for c in m["ml"]] == D.CHECKS == [c["t"] for c in m["rule"]]
    assert m["ml_first_alarm"] == next(c["t"] for c in m["ml"] if c["alarm"])
    assert m["rule_first_alarm"] == next(c["t"] for c in m["rule"] if c["alarm"])


def test_player_hides_outcome_until_the_end_and_carries_the_numbers():
    m = D.made_up()
    m.update(ml_label="ml", rule_label="rule")
    html = player()(m, None, None)
    payload = json.loads(re.search(r"const I = (\{.*?\});\n", html, re.S).group(1))
    assert payload["ml"] == m["ml"] and payload["ml_first_alarm"] == 4.0 and payload["success"] is False
    assert "True outcome" in html and "t >= I.seconds" in html            # shown only once the clock reaches the end
    assert "no video for this attempt" in html


def test_plain_names():
    assert D.plain("joint_cmd5__std") == "gripper command: variation"
    assert D.plain("track_err1__mean") == "shoulder lift tracking error: average"
    assert D.plain("grip_grasp_time") == "when the gripper was told to close"


@pytest.mark.skipif(not HAVE_MODEL, reason="no frozen model, and API model not built (python serving/monitor.py)")
def test_every_alarm_time_can_be_explained():
    """The frozen model checks at 5 s only; a held-out alarm at another time must not break the sensors panel."""
    m = D.deployed()
    assert all(D.deployed_check(t) in m.models for t in D.CHECKS)
    if m.info.get("frozen"):
        assert {D.deployed_check(t) for t in D.CHECKS} == {5}


@pytest.mark.skipif(not HAVE_REAL, reason="real-arm data not downloaded")
def test_ready_clips_count_as_videos(tmp_path, monkeypatch):
    D._attempts(), D.episodes_meta()               # cached from the real folder first
    monkeypatch.setattr(D, "CLIPS", tmp_path)
    monkeypatch.setattr(D, "REAL", tmp_path)       # no dataset videos
    ep = int(D._attempts().episode.iloc[0])
    (tmp_path / f"episode_{ep}_top.mp4").write_bytes(b"x")
    assert not D.attempts().videos.any()
    (tmp_path / f"episode_{ep}_front.mp4").write_bytes(b"x")
    a = D.attempts()
    assert a[a.videos].episode.tolist() == [ep] and D.clip(ep, "top") == tmp_path / f"episode_{ep}_top.mp4"


@pytest.mark.skipif(not HAVE_MODEL, reason="no frozen model, and API model not built (python serving/monitor.py)")
def test_feature_names_match_the_deployed_model():
    from serving.monitor import load_monitor

    m = load_monitor("armnetbench")
    for t in m.check_steps:                        # frozen: 5 s only; placeholder: every time in D.CHECKS
        assert m.models[t].n_features_in_ == len(D.feature_names())
    assert all(D.plain(n) for n in D.feature_names())


@pytest.mark.skipif(not HAVE_REAL, reason="real-arm data not downloaded")
def test_attempts_are_development_only_and_readings_match_the_api_inputs():
    import pandas as pd
    from serving.monitor import INPUTS

    a = D.attempts()
    sp = pd.read_csv(ROOT / "data" / "splits" / "armnetbench_splits.csv").set_index("episode_index")
    assert (sp.loc[a.episode, "split"] == "dev").all()
    R = D.readings(int(a.episode.iloc[0]))
    assert R.shape[1] == len(INPUTS["armnetbench"]) == 12


@pytest.mark.skipif(not HAVE_REAL, reason="real-arm data not downloaded")
def test_heldout_scores_come_from_the_evaluation_files():
    import pandas as pd

    ep = int(D.attempts().episode.iloc[0])
    h = D.heldout(ep)
    ml = pd.read_csv(D.ML_FILE)
    ml = ml[ml.id == ep].sort_values("t")
    assert [c["t"] for c in h["ml"]] == ml.t.astype(float).tolist()
    assert [c["alarm"] for c in h["ml"]] == (ml.score > ml.thr_fa10).tolist()


@pytest.mark.skipif(not (HAVE_REAL and HAVE_MODEL), reason="real-arm data or API model missing")
def test_top_sensors_add_up_with_the_model_risk():
    """SHAP values plus the bias give the model's log-odds, so the explanation is the model's own."""
    import numpy as np
    from serving.monitor import featurize, load_monitor, to_channels

    ep, t = int(D.attempts().episode.iloc[0]), 5
    m = load_monitor("armnetbench")
    X, ch = to_channels("armnetbench", D.readings(ep)[: t * D.HZ][None])
    F = featurize("armnetbench", X, ch)
    contrib = m.models[t].predict(F, pred_contrib=True)[0]
    p = m.models[t].predict_proba(F)[0, 1]
    assert abs(1 / (1 + np.exp(-contrib.sum())) - p) < 1e-6
    top = D.top_sensors(ep, t)
    assert len(top) == 5 and (top.push.diff().dropna() <= 0).all()


def test_the_sensors_heading_never_claims_an_alarm_that_did_not_happen():
    h = player("sensors_heading")
    assert h(5, 5, True) == "Sensors behind the ML alarm at 5 s"
    assert h(5, 5, False) == h(5, 8, False) == "Sensors that raised the risk most at 5 s (no alarm)"
    assert h(5, 6, True) == "Sensors that raised the risk most at 5 s"     # held-out alarm at 6 s, model checked at 5 s
    assert "alarm" not in h(None, None, False)
