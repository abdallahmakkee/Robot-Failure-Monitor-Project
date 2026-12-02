"""Tests for the E15 correction: the label gate's fallback, the clip -> attempt mapping, and no lockbox access."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e15_watched_sample as W  # noqa: E402

TYPES = W.TYPES
REAL = W.LABELS.exists() and W.KEY.exists() and W.SPLITS.exists()
needs_real = pytest.mark.skipif(not REAL, reason="task 06 labels, key or splits not present")


def synthetic(tmp_path, n_agree: int, lockbox_one: bool = False):
    """30 clips, 10 per automatic type; the first n_agree watched labels agree, the rest disagree."""
    auto = [t for t in TYPES for _ in range(10)]
    watched = [a if i < n_agree else TYPES[(TYPES.index(a) + 1) % 3] for i, a in enumerate(auto)]
    clips = [f"clip_{i + 1:02d}" for i in range(30)]
    demos = [f"demo_{i}" for i in range(30)]
    lab = pd.DataFrame({"clip": clips, "demo": demos, "failure_type_estimate": auto, "watched_type": watched,
                        "sure": "yes"})
    key = lab[["clip", "demo", "failure_type_estimate"]]
    splits = pd.DataFrame({"demo": demos + ["demo_lb"], "split": ["dev"] * 30 + ["lockbox"]})
    if lockbox_one:
        splits.loc[0, "split"] = "lockbox"
    for name, df in (("lab.csv", lab), ("key.csv", key), ("splits.csv", splits)):
        df.to_csv(tmp_path / name, index=False)
    return tmp_path / "lab.csv", tmp_path / "key.csv", tmp_path / "splits.csv"


@pytest.mark.parametrize("n_agree, automatic", [(30, True), (27, True), (26, False), (22, False), (0, False)])
def test_gate_falls_back_below_27(tmp_path, n_agree, automatic):
    lab = W.load_watched(*synthetic(tmp_path, n_agree))
    g = W.gate(lab)
    assert g["agree"] == n_agree
    assert g["use_automatic_labels"] is automatic
    assert g["primary"].startswith("automatic" if automatic else "watched")


def test_mapping_mismatch_is_caught(tmp_path):
    lab_f, key_f, sp_f = synthetic(tmp_path, 22)
    key = pd.read_csv(key_f)
    key.loc[[0, 1], "demo"] = key.loc[[1, 0], "demo"].to_numpy()       # two clips point to swapped attempts
    key.to_csv(key_f, index=False)
    with pytest.raises(AssertionError, match="mapping"):
        W.load_watched(lab_f, key_f, sp_f)


def test_watched_lockbox_attempt_is_refused(tmp_path):
    with pytest.raises(AssertionError, match="development"):
        W.load_watched(*synthetic(tmp_path, 22, lockbox_one=True))


def test_predictions_outside_development_are_refused(tmp_path):
    *_, sp_f = synthetic(tmp_path, 22)
    W.assert_development_only(pd.DataFrame({"id": ["demo_0", "demo_5"]}), sp_f)
    with pytest.raises(AssertionError, match="non-development"):
        W.assert_development_only(pd.DataFrame({"id": ["demo_0", "demo_lb"]}), sp_f)


@needs_real
def test_real_labels_trigger_the_fallback_and_map_to_the_key():
    lab = W.load_watched()                                   # asserts mapping, known types, development split
    key = pd.read_csv(W.KEY)
    assert list(lab.sort_values("clip").demo) == list(key.sort_values("clip").demo)
    assert (lab.sort_values("clip").failure_type_estimate.to_numpy()
            == key.sort_values("clip").failure_type_estimate.to_numpy()).all()
    g = W.gate(lab)
    assert g["agree"] == 22 and not g["use_automatic_labels"]
    assert lab.failure_type_estimate.value_counts().to_dict() == {t: 10 for t in TYPES}


@needs_real
def test_saved_predictions_are_development_only():
    for f in sorted((ROOT / "reports" / "predictions").glob("robomimic_*.csv")):
        W.assert_development_only(pd.read_csv(f, usecols=["id"]))


@pytest.mark.skipif(not (W.OUT / "watched_detection_by_type.csv").exists(), reason="E15 watched outputs not built")
def test_outputs_use_exactly_the_30_watched_attempts():
    d = pd.read_csv(W.OUT / "watched_detection_by_type.csv")
    assert (d.groupby(["tier", "t", "model"]).n_watched.sum() == 30).all()
    assert set(d.watched_type) == set(TYPES)
    pt = pd.read_csv(W.OUT / "watched_prediction_test.csv")
    assert set(pt.verdict) <= {"confirmed", "opposite", "inconclusive"}
