"""Tests for task 06: the label-check sample and scoring, and the policy-guess output."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import task06_label_check as LC  # noqa: E402

KEY = LC.KEY


@pytest.fixture()
def tmp_check(tmp_path, monkeypatch):
    """A synthetic key and sheet in a temporary folder."""
    rng = np.random.default_rng(0)
    types = np.repeat(LC.TYPES, 10)
    key = pd.DataFrame({"clip": [f"clip_{i + 1:02d}" for i in range(30)], "demo": [f"demo_{i}" for i in range(30)],
                        "checkpoint": 7, "failure_type_estimate": rng.permutation(types), "can_max_lift_m": 0.1,
                        "recomputed_type": "", "recomputed_matches": True})
    key["recomputed_type"] = key.failure_type_estimate
    monkeypatch.setattr(LC, "OUT", tmp_path)
    monkeypatch.setattr(LC, "KEY", tmp_path / "key.csv")
    monkeypatch.setattr(LC, "SHEET", tmp_path / "sheet.csv")
    key.to_csv(tmp_path / "key.csv", index=False)
    return key, tmp_path


def write_sheet(path, key, watched):
    pd.DataFrame({"clip": key["clip"], "watched_type": watched, "sure": "yes", "what_happened": ""}).to_csv(
        path / "sheet.csv", index=False)


def test_full_agreement_uses_the_automatic_types(tmp_check):
    key, p = tmp_check
    write_sheet(p, key, key.failure_type_estimate)
    LC.score()
    text = (p / "label_check.md").read_text(encoding="utf-8")
    assert "**Agreement: 30 of 30**" in text and "use the automatic types" in text


def test_below_27_reports_watched_sample_only_and_unclear_counts_against(tmp_check):
    key, p = tmp_check
    w = key.failure_type_estimate.copy()
    w.iloc[:3] = "unclear"
    w.iloc[3] = "success"                            # 26 of 30 agree
    write_sheet(p, key, w)
    LC.score()
    text = (p / "label_check.md").read_text(encoding="utf-8")
    assert "**Agreement: 26 of 30**" in text and "report per-type results only for the watched sample" in text
    res = pd.read_csv(p / "label_check_results.csv")
    assert (~res.agree).sum() == 4 and "## Disagreements" in text


def test_exactly_27_passes(tmp_check):
    key, p = tmp_check
    w = key.failure_type_estimate.copy()
    w.iloc[:3] = "unclear"
    write_sheet(p, key, w)
    LC.score()
    assert "use the automatic types" in (p / "label_check.md").read_text(encoding="utf-8")


def test_blank_or_unknown_entries_are_refused(tmp_check):
    key, p = tmp_check
    w = key.failure_type_estimate.copy()
    w.iloc[5] = ""
    w.iloc[6] = "fell over"
    write_sheet(p, key, w)
    with pytest.raises(SystemExit, match="clip_06"):
        LC.score()


def test_wilson_interval():
    lo, hi = LC.wilson(27, 30)
    assert 0.73 < lo < 0.75 and 0.96 < hi < 0.97


@pytest.mark.skipif(not KEY.exists(), reason="label-check sample not picked")
def test_picked_sample_is_development_failures_10_per_type_and_blind():
    key = pd.read_csv(KEY)
    sp = pd.read_csv(ROOT / "data" / "splits" / "robomimic_splits.csv").set_index("demo")
    assert (sp.loc[key.demo, "split"] == "dev").all() and (sp.loc[key.demo, "success"] == 0).all()
    assert key.demo.is_unique and key.failure_type_estimate.value_counts().to_dict() == {t: 10 for t in LC.TYPES}
    assert key.recomputed_matches.all()
    sheet = pd.read_csv(ROOT / "reports" / "task06" / "label_sheet.csv")
    assert list(sheet["clip"]) == list(key["clip"])
    assert not {"demo", "failure_type_estimate", "checkpoint", "can_max_lift_m"} & set(sheet.columns)
