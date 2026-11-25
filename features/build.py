"""Shared feature module (Checklist task 04, taken over from Abdallah by Christia, Nov 25).

One piece of code turns the first T steps of an attempt into the numbers every model and rule uses, so
rules and models see exactly the same inputs and nothing after T can leak in.

    build_features(dataset, tier, prefix_steps) -> DataFrame, one row per attempt (index "id"),
        columns "<channel>__<stat>" for stat in last, mean, std, min, max, change
    load_prefix(dataset, tier, prefix_steps) -> (ids, X, channels)
        the raw first T steps (n x T x C), for Rasha's rules and the sequence model (M5)

Datasets and tiers
    robomimic   cheap: end-effector position (3), gripper (2), joint positions (7), joint velocities (7),
                       commanded actions (7)                                              = 26 channels
                full:  cheap + can position (3), gripper-to-can offset (3) and distance (1) = 33 channels
                object[0, 0:7] is junk at step 0 (team rule), so step 0 copies step 1 for those channels.
    armnetbench cheap only: joint positions (6), joint commands (6), tracking error = command - position (6)
                No task input: ML is compared without the task against rules given the task.

Leakage rules (tested in tests/test_features.py)
    - Only steps 0 .. prefix_steps-1 are sliced; every statistic is computed on that slice alone.
    - Attempts with fewer than prefix_steps recorded steps (the real arm ended before T) are dropped,
      never padded: on the real arm, length gives the outcome away (successes median 11 s, failures 24 s).
    - Episode length is used only to drop attempts; it is never a feature.
    - Every feature comes from one attempt's own readings. Nothing is fitted across attempts here
      (no scaling, no imputation), so returning lockbox rows leaks nothing; scaling happens inside the
      model pipeline, inside the training folds. Callers keep only split == "dev" until Dec 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CAN_FILE = ROOT / "data" / "raw" / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5"
REAL_DIR = ROOT / "data" / "raw" / "armnetbench"

STATS = ("last", "mean", "std", "min", "max", "change")
TIERS = {"robomimic": ("cheap", "full"), "armnetbench": ("cheap",)}
CAN_HORIZON = 150                 # every Can attempt is 150 steps (task 01)
REAL_HORIZON = 8 * 20             # longest real-arm prediction time is 8 s at 20 Hz


def _names(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


CAN_CHEAP = (_names("eef_pos", 3) + _names("gripper_qpos", 2) + _names("joint_pos", 7)
             + _names("joint_vel", 7) + _names("action", 7))
CAN_FULL = CAN_CHEAP + _names("can_pos", 3) + _names("can_to_eef", 3) + ["can_to_eef_dist"]
REAL_CHEAP = _names("joint_pos", 6) + _names("joint_cmd", 6) + _names("track_err", 6)


@dataclass
class Raw:
    """Readings for every attempt up to a fixed horizon, NaN after an attempt ends."""
    ids: np.ndarray                    # attempt ids (Can demo name, real-arm episode_index)
    X: dict                            # tier -> n x horizon x C
    length: np.ndarray                 # recorded steps per attempt (used only to drop, never a feature)
    channels: dict                     # tier -> list of channel names


# ============================================================================ loading
def _load_can() -> Raw:
    import h5py

    meta = pd.read_csv(PROC / "robomimic_attempts_clean.csv")
    keys = ["robot0_eef_pos", "robot0_gripper_qpos", "robot0_joint_pos", "robot0_joint_vel", "object"]
    arr = {k: [] for k in keys + ["actions"]}
    lengths = []
    with h5py.File(CAN_FILE, "r") as f:
        for d in meta.demo:
            g = f["data"][d]
            for k in keys:
                arr[k].append(g["obs"][k][:CAN_HORIZON])
            arr["actions"].append(g["actions"][:CAN_HORIZON])
            lengths.append(g["actions"].shape[0])
    arr = {k: np.stack(v).astype(float) for k, v in arr.items()}
    obj = arr.pop("object")
    rel = obj[:, :, 0:7].copy()
    rel[:, 0, :] = rel[:, 1, :]                  # team rule: skip object[0, 0:7]
    can_pos = obj[:, :, 7:10]                    # absolute can position (task 01 finding)
    cheap = np.concatenate([arr["robot0_eef_pos"], arr["robot0_gripper_qpos"], arr["robot0_joint_pos"],
                            arr["robot0_joint_vel"], arr["actions"]], axis=2)
    full = np.concatenate([cheap, can_pos, rel[:, :, 0:3],
                           np.linalg.norm(rel[:, :, 0:3], axis=2, keepdims=True)], axis=2)
    return Raw(ids=meta.demo.to_numpy(), X={"cheap": cheap, "full": full}, length=np.array(lengths),
               channels={"cheap": CAN_CHEAP, "full": CAN_FULL})


def _load_real() -> Raw:
    meta = pd.read_csv(PROC / "armnetbench_episodes_clean.csv")
    files = sorted((REAL_DIR / "data").rglob("*.parquet"))
    fr = pd.concat([pd.read_parquet(p, columns=["episode_index", "frame_index", "observation.state", "action"])
                    for p in files], ignore_index=True)
    fr = fr[fr.episode_index.isin(meta.episode_index)]
    length = fr.groupby("episode_index").frame_index.max().add(1).reindex(meta.episode_index).fillna(0)
    fr = fr[fr.frame_index < REAL_HORIZON]
    pos = {e: i for i, e in enumerate(meta.episode_index)}
    s = np.stack(fr["observation.state"].to_numpy()).astype(float)
    a = np.stack(fr["action"].to_numpy()).astype(float)
    X = np.full((len(meta), REAL_HORIZON, 18), np.nan)
    r, c = fr.episode_index.map(pos).to_numpy(), fr.frame_index.to_numpy()
    X[r, c, 0:6], X[r, c, 6:12], X[r, c, 12:18] = s, a, a - s
    return Raw(ids=meta.episode_index.to_numpy(), X={"cheap": X}, length=length.to_numpy(dtype=int),
               channels={"cheap": REAL_CHEAP})


@lru_cache(maxsize=2)
def load_raw(dataset: str) -> Raw:
    if dataset == "robomimic":
        return _load_can()
    if dataset == "armnetbench":
        return _load_real()
    raise ValueError(f"unknown dataset {dataset!r}")


# ============================================================================ features
def load_prefix(dataset: str, tier: str, prefix_steps: int, raw: Raw | None = None):
    """First prefix_steps steps of every attempt still running at T: (ids, X n x T x C, channel names)."""
    if tier not in TIERS.get(dataset, ()):
        raise ValueError(f"{dataset} has no {tier!r} tier (tiers: {TIERS.get(dataset)})")
    raw = raw if raw is not None else load_raw(dataset)
    horizon = raw.X[tier].shape[1]
    if not 1 <= prefix_steps <= horizon:
        raise ValueError(f"prefix_steps must be 1..{horizon}, got {prefix_steps}")
    keep = raw.length >= prefix_steps                     # ended before T -> dropped, never padded
    X = raw.X[tier][keep, :prefix_steps].copy()           # the only read of the readings
    if np.isnan(X).any():
        raise ValueError("missing readings inside a kept prefix; check the cleaning (task 01)")
    return raw.ids[keep], X, list(raw.channels[tier])


def summarise(X: np.ndarray, channels: list[str]) -> pd.DataFrame:
    """Per-channel summaries of a prefix (n x T x C -> n x 6C), named <channel>__<stat>."""
    parts = {"last": X[:, -1], "mean": X.mean(1), "std": X.std(1), "min": X.min(1), "max": X.max(1),
             "change": X[:, -1] - X[:, 0]}
    cols = {f"{ch}__{st}": parts[st][:, j] for st in STATS for j, ch in enumerate(channels)}
    return pd.DataFrame(cols)


def build_features(dataset: str, tier: str, prefix_steps: int, raw: Raw | None = None) -> pd.DataFrame:
    """Summary features of the first prefix_steps steps, one row per attempt still running at T."""
    ids, X, channels = load_prefix(dataset, tier, prefix_steps, raw)
    df = summarise(X, channels)
    df.index = pd.Index(ids, name="id")
    return df
