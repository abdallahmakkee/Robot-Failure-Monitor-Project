"""Shared prediction-file format (Checklist task 04): every model and rule writes the same columns.

File: reports/predictions/<dataset>_<model>.csv, one row per test attempt and setting.

    dataset   robomimic | armnetbench
    id        attempt id (Can demo name, real-arm episode_index)
    tier      cheap | full
    t         prediction time: Can steps (15, 30, 45, 60), real arm seconds (2, 4, 5, 6, 8)
    model     M1_logreg, M2_rf, M3_gbt, M4_oneclass, M5_seq, or a rule (R0-R9, S1, T1), A5/A1/A3
    fold      the held-out checkpoint or policy (unseen-policy folds, development data only)
    y         1 = failure (positive class), 0 = success
    score     raw output, higher = more likely to fail
    thr_fa05, thr_fa10, thr_fa20, thr_bar
              thresholds chosen on validation folds only for that test fold (alarm if score >= thr)
Optional: prob (calibrated risk), balance (none | weights | undersample), val_detection (rules: validation
detection at the operating point; the best rule is chosen on this, never on test results).

Why one format: the paired bootstrap compares two approaches attempt by attempt, so every file must
describe the same attempts the same way.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "reports" / "predictions"

REQUIRED = ["dataset", "id", "tier", "t", "model", "fold", "y", "score",
            "thr_fa05", "thr_fa10", "thr_fa20", "thr_bar"]
OPTIONAL = ["prob", "balance", "val_detection"]
DATASETS = {"robomimic", "armnetbench"}
TIERS = {"cheap", "full"}
TIMES = {"robomimic": {15, 30, 45, 60}, "armnetbench": {2, 4, 5, 6, 8}}


def validate(df: pd.DataFrame) -> None:
    """Raise ValueError with every problem found, so a bad file never reaches the comparison table."""
    problems = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    extra = [c for c in df.columns if c not in REQUIRED + OPTIONAL]
    if extra:
        problems.append(f"unknown columns {extra} (allowed extras: {OPTIONAL})")
    if not set(df.dataset.unique()) <= DATASETS:
        problems.append(f"dataset must be one of {sorted(DATASETS)}")
    if not set(df.tier.unique()) <= TIERS:
        problems.append(f"tier must be one of {sorted(TIERS)}")
    if (df.dataset == "armnetbench").any() and (df[df.dataset == "armnetbench"].tier != "cheap").any():
        problems.append("armnetbench has the cheap tier only")
    for ds, times in TIMES.items():
        bad = set(df[df.dataset == ds].t.unique()) - times
        if bad:
            problems.append(f"{ds}: unknown prediction times {sorted(bad)} (allowed {sorted(times)})")
    if not set(pd.unique(df.y)) <= {0, 1}:
        problems.append("y must be 0 (success) or 1 (failure)")
    num = ["score", "thr_fa05", "thr_fa10", "thr_fa20", "thr_bar"] + [c for c in ("prob", "val_detection") if c in df]
    for c in num:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.isna().any() or not np.isfinite(v).all():
            problems.append(f"{c} has missing or non-numeric values")
    if "prob" in df and ((df.prob < 0) | (df.prob > 1)).any():
        problems.append("prob must be between 0 and 1")
    key = ["dataset", "id", "tier", "t", "model"] + (["balance"] if "balance" in df else [])
    if df.duplicated(key).any():
        problems.append(f"duplicate rows for the same {key}")
    if problems:
        raise ValueError("prediction file not in the shared format:\n  - " + "\n  - ".join(problems))


def write(df: pd.DataFrame, dataset: str, model: str, out_dir: Path = PRED_DIR) -> Path:
    """Validate, order the columns and save reports/predictions/<dataset>_<model>.csv."""
    validate(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = REQUIRED + [c for c in OPTIONAL if c in df.columns]
    path = out_dir / f"{dataset}_{model}.csv"
    df[cols].to_csv(path, index=False)
    return path


def read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate(df)
    return df
