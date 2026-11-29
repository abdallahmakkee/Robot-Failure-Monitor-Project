"""The frozen full-sensor model in the stop-and-retry loop (E3 third note; serving/loop_monitors.py M2_rf_full): only the
frozen file is served, and it scores an attempt exactly as the evaluation's features do."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import serving.loop_monitors as lm  # noqa: E402

HAVE_CAN = (ROOT / "data" / "splits" / "robomimic_splits.csv").exists() and \
    (ROOT / "data" / "raw" / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5").exists()


def test_full_model_is_the_frozen_file():
    m = lm.build_full()
    e = json.loads(lm.FROZEN.read_text(encoding="utf-8"))["models"]["robomimic/full"]
    assert m.info["sha256"] == e["sha256"] and m.check_steps == {45: 45} and len(m.inputs) == 33
    assert m.bundle["thresholds"]["fa05"] == e["thresholds"]["fa05"]


def test_a_different_file_or_no_freeze_is_refused(tmp_path, monkeypatch):
    e = json.loads(lm.FROZEN.read_text(encoding="utf-8"))
    f = tmp_path / "frozen_model.json"
    monkeypatch.setattr(lm, "FROZEN", f)
    e["models"]["robomimic/full"]["sha256"] = "0" * 64
    f.write_text(json.dumps(e))
    with pytest.raises(RuntimeError, match="SHA-256"):
        lm.load("M2_rf_full")
    del e["models"]["robomimic/full"]
    f.write_text(json.dumps(e))
    with pytest.raises(RuntimeError, match="no frozen"):
        lm.load("M2_rf_full")


def test_an_r11_artifact_that_is_not_the_frozen_rule_is_refused(tmp_path, monkeypatch):
    e = lm.frozen_rule_entry()
    info = {"params": e["setting"], "direction": e["direction"], "frozen": True}
    monkeypatch.setattr(lm, "ARTIFACTS", tmp_path)
    joblib.dump(lm.RuleMonitor({}, e["threshold"], info=info), tmp_path / "robomimic_rule_R11.joblib")
    assert lm.load("rule_R11").threshold == e["threshold"]
    for bad in (lm.RuleMonitor({}, e["threshold"] + 0.01, info=info),
                lm.RuleMonitor({}, e["threshold"], info={**info, "frozen": False})):
        joblib.dump(bad, tmp_path / "robomimic_rule_R11.joblib")
        with pytest.raises(RuntimeError, match="refusing"):
            lm.load("rule_R11")


def test_wrong_readings_are_refused():
    m = lm.build_full()
    with pytest.raises(ValueError):
        m.check(np.zeros((45, 26)), 45)
    with pytest.raises(ValueError):
        m.check(np.zeros((44, 33)), 45)


@pytest.mark.skipif(not HAVE_CAN, reason="Can data not downloaded")
def test_scores_equal_the_experiment_features_even_with_junk_at_step_0():
    import h5py
    import pandas as pd
    from features.build import CAN_FILE, build_features

    sp = pd.read_csv(ROOT / "data" / "splits" / "robomimic_splits.csv")
    demos = sp[sp.split == "dev"].demo.tolist()[:8]
    m = lm.build_full()
    F = build_features("robomimic", "full", 45).loc[demos].to_numpy(dtype=float)
    want = m.bundle["model"].predict_proba(F)[:, 1]
    with h5py.File(CAN_FILE, "r") as f:
        for d, w in zip(demos, want):
            g, o = f["data"][d], f["data"][d]["obs"]
            obj = o["object"][:60]                                 # as the loop sends it: step 0 not repaired
            R = np.concatenate([o["robot0_eef_pos"][:60], o["robot0_gripper_qpos"][:60], o["robot0_joint_pos"][:60],
                                o["robot0_joint_vel"][:60], g["actions"][:60], obj[:, 7:10], obj[:, :3],
                                np.linalg.norm(obj[:, :3], axis=1, keepdims=True)], axis=1)
            assert m.check(R, 45)["risk"] == pytest.approx(w, abs=1e-12)
