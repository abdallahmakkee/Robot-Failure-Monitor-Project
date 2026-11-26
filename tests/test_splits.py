"""Tests for the frozen splits (scripts/make_splits.py). Skipped until the split files exist."""
import hashlib
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
CAN, REAL, SUMS = SPLITS / "robomimic_splits.csv", SPLITS / "armnetbench_splits.csv", SPLITS / "SHA256SUMS"

pytestmark = pytest.mark.skipif(not (CAN.exists() and REAL.exists()), reason="split files not made yet")


def test_checksums_unchanged():
    """The split files are frozen: any edit after the sign-off fails here."""
    for line in SUMS.read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        assert hashlib.sha256((SPLITS / name).read_bytes()).hexdigest() == digest, f"{name} changed after freezing"


def test_can_rules():
    df = pd.read_csv(CAN)
    clean = pd.read_csv(ROOT / "data" / "processed" / "robomimic_attempts_clean.csv")
    assert set(df.demo) == set(clean.demo) and df.demo.is_unique
    assert (df[df.checkpoint <= 6].split == "excluded").all()
    assert (df[df.checkpoint.isin([8, 11])].split == "lockbox").all()
    assert set(df[df.split == "dev"].checkpoint) == {7, 9, 10, 12}
    for ck, d in df[df.checkpoint.isin([7, 9, 10, 12])].groupby("checkpoint"):
        share = (d.split == "lockbox").mean()
        assert abs(share - 0.20) < 0.01, f"checkpoint {ck}: {share:.1%} in the lockbox"
        for outcome, o in d.groupby("success"):    # success rate kept in both parts
            assert abs((o.split == "lockbox").mean() - 0.20) < 0.02


def test_real_rules():
    df = pd.read_csv(REAL)
    clean = pd.read_csv(ROOT / "data" / "processed" / "armnetbench_episodes_clean.csv")
    assert set(df.episode_index) == set(clean.episode_index) and df.episode_index.is_unique
    lock = set(df[df.split == "lockbox"].policy_type)
    assert len(lock) == 2, "the real-arm lockbox must be 2 whole policies"
    assert not (set(df[df.split == "dev"].policy_type) & lock), "a lockbox policy also appears in development"
    assert df.groupby("policy_type").split.nunique().max() == 1, "a policy is split across dev and lockbox"


def test_folds_only_on_dev():
    for f in (CAN, REAL):
        df = pd.read_csv(f)
        fold_cols = [c for c in df.columns if c.startswith("fold_")]
        assert df.loc[df.split != "dev", fold_cols].isna().all().all(), f"{f.name}: fold set on a non-dev row"
        assert df.loc[df.split == "dev", "fold_unseen"].notna().all()


def test_fold_task_is_the_task_on_dev_rows_only():
    df = pd.read_csv(REAL)
    dev = df.split == "dev"
    assert (df.loc[dev, "fold_task"] == df.loc[dev, "task"]).all()
    assert df.loc[~dev, "fold_task"].isna().all()
    assert "fold_task" not in pd.read_csv(CAN).columns, "the simulator has one task, so no task folds"
