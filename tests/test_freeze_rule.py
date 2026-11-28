"""Freezing rule R11 for the simulator's cheap sensors (selection memo, R5; serving/loop_monitors.py freeze_rule).

Checks: the freeze is deterministic, survives the JSON round trip into configs/frozen_model.json, matches task 03's
validation detection, gives the memo's test what it needs, and the loop refuses to serve an R11 other than the frozen one.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import serving.loop_monitors as lm  # noqa: E402

HAVE_CAN = (ROOT / "data" / "splits" / "robomimic_splits.csv").exists() and any((ROOT / "data" / "raw").rglob("*.hdf5"))
need_can = pytest.mark.skipif(not HAVE_CAN, reason="Can data not downloaded")


def test_only_the_memo_rule_can_be_frozen():
    with pytest.raises(ValueError):
        lm.freeze_rule("armnetbench", "cheap", "R1")
    with pytest.raises(ValueError):
        lm.freeze_rule("robomimic", "full", "R11")


@need_can
def test_freeze_is_deterministic_and_matches_task03():
    a, b = lm.freeze_rule("robomimic", "cheap", "R11"), lm.freeze_rule("robomimic", "cheap", "R11")
    assert a == b
    assert {"setting", "threshold", "direction", "frozen_by"} <= set(a)      # what the memo and its test read
    assert a["check_step"] == 45 and a["false_alarm_target"] == 0.05
    s = pd.read_csv(ROOT / "reports" / "rules" / "summary_robomimic.csv")
    row = s[(s.variant == "main") & (s.tier == "cheap") & (s.t == 45) & (s.rule == "R11")]
    assert len(row) == 1 and abs(row.val_detection.iloc[0] - a["validation_detection"]) < 1e-4


def _frozen_file(tmp_path, entry):
    f = tmp_path / "frozen_model.json"
    f.write_text(json.dumps({"models": {"robomimic/cheap": {"deployed": "R11", **entry}}}, default=str))
    return f


@need_can
def test_loop_rule_matches_the_freeze(tmp_path, monkeypatch):
    entry = json.loads(json.dumps(lm.freeze_rule("robomimic", "cheap", "R11"), default=str))   # as stored
    monkeypatch.setattr(lm, "FROZEN", _frozen_file(tmp_path, entry))
    m = lm.build_rule()
    assert m.info["frozen"] and m.threshold == entry["threshold"] and m.info["params"] == entry["setting"]


@need_can
def test_loop_refuses_a_rule_other_than_the_frozen_one(tmp_path, monkeypatch):
    entry = lm.freeze_rule("robomimic", "cheap", "R11")
    monkeypatch.setattr(lm, "FROZEN", _frozen_file(tmp_path, {**entry, "threshold": entry["threshold"] + 0.01}))
    with pytest.raises(RuntimeError, match="refusing"):
        lm.build_rule()


def test_no_freeze_yet_means_not_frozen(tmp_path, monkeypatch):
    f = tmp_path / "frozen_model.json"
    f.write_text(json.dumps({"models": {"robomimic/cheap": {"deployed": "R11", "todo": "TODO Rasha"}}}))
    monkeypatch.setattr(lm, "FROZEN", f)
    assert lm.frozen_rule_entry() is None
