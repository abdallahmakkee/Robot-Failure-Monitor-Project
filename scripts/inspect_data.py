"""Map what is inside both datasets before any cleaning.

Writes:
    reports/eda/data_structure.txt     human-readable structure of both datasets
    reports/eda/robomimic_attempts.csv one row per RoboMimic attempt (length, success, first success step)

Usage (from the project folder, with the virtual environment active):
    python scripts/inspect_data.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "reports" / "eda"
OUT.mkdir(parents=True, exist_ok=True)

LABEL_HINTS = re.compile(
    r"success|outcome|label|fail|policy|model|source|quality|subopt|human|teleop|demo|task|checkpoint|operator",
    re.I,
)

report = []


def say(line: str = "") -> None:
    print(line)
    report.append(line)


# ---------------------------------------------------------------- RoboMimic
def inspect_robomimic() -> None:
    say("=" * 78)
    say("ROBOMIMIC CAN MG (simulator)")
    say("=" * 78)
    files = list((RAW / "robomimic").rglob("*.hdf5"))
    if not files:
        say("No .hdf5 file found under data/raw/robomimic/. Run scripts/download_data.py first.")
        return
    import h5py

    path = files[0]
    say(f"File: {path.relative_to(ROOT).as_posix()}  ({path.stat().st_size / 1e9:.2f} GB)")
    with h5py.File(path, "r") as f:
        say(f"Top-level groups: {list(f.keys())}")
        data = f["data"]
        for k, v in data.attrs.items():
            text = v if isinstance(v, (str, bytes)) else repr(v)
            text = text.decode() if isinstance(text, bytes) else text
            say(f"data.attrs[{k!r}] = {text[:600]}")

        if "mask" in f:
            say("Filter keys in /mask:")
            for k in f["mask"].keys():
                say(f"  {k}: {len(f['mask'][k])} attempts")

        demos = sorted(data.keys(), key=lambda s: int(re.sub(r"\D", "", s) or -1))
        say(f"Number of attempts: {len(demos)}")
        say(f"First keys in numeric order: {demos[:3]} ... last: {demos[-3:]}")

        first = data[demos[0]]
        say(f"Keys in one attempt ({demos[0]}): {list(first.keys())}")
        say("Attributes of one attempt (long values cut to 120 characters):")
        for k, v in first.attrs.items():
            say(f"  {k}: {str(v)[:120]}")
        for k in first.keys():
            obj = first[k]
            if hasattr(obj, "shape"):
                say(f"  {k}: shape {obj.shape}, dtype {obj.dtype}")
        if "obs" in first:
            say("Observation keys (shape, dtype, first-step values):")
            for k in first["obs"].keys():
                arr = first["obs"][k]
                say(f"  obs/{k}: shape {arr.shape}, dtype {arr.dtype}, step0 {np.round(arr[0], 3).tolist()}")

        rows = []
        for i, d in enumerate(demos):
            g = data[d]
            rewards = g["rewards"][()] if "rewards" in g else np.array([])
            dones = g["dones"][()] if "dones" in g else np.array([])
            hit = np.flatnonzero(rewards > 0)
            rows.append(
                {
                    "demo": d,
                    "order_index": i,
                    "checkpoint_guess": i // 300,
                    "length": int(g["actions"].shape[0]) if "actions" in g else int(g.attrs.get("num_samples", -1)),
                    "success": bool(hit.size),
                    "first_success_step": int(hit[0]) if hit.size else -1,
                    "reward_max": float(rewards.max()) if rewards.size else np.nan,
                    "done_sum": int(dones.sum()) if dones.size else -1,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "robomimic_attempts.csv", index=False)

    say("")
    say(f"Attempt length: min {df.length.min()}, max {df.length.max()}, unique {sorted(df.length.unique())[:10]}")
    say(f"Successes: {df.success.sum()} of {len(df)} ({df.success.mean():.1%})")
    s = df.loc[df.success, "first_success_step"]
    if len(s):
        say(f"First success step: min {s.min()}, median {s.median():.0f}, max {s.max()}")
    say("Success rate by checkpoint (assumes 300 attempts per checkpoint, stored in order):")
    by = df.groupby("checkpoint_guess").agg(n=("success", "size"), successes=("success", "sum"))
    by["rate"] = (by.successes / by.n).round(3)
    for cp, n, succ, rate in by.itertuples():
        say(f"  checkpoint {int(cp):2d}: {int(succ):3d}/{int(n)} = {float(rate):.1%}")


# -------------------------------------------------------------- ArmNetBench
def _as_text(v) -> str:
    """Hashable, readable version of any cell (lists, arrays, dicts included)."""
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, default=str)[:200]
    return repr(v)[:200]


def describe_table(df: pd.DataFrame, name: str) -> None:
    say(f"[{name}] {len(df)} rows x {df.shape[1]} columns")
    for c in df.columns:
        try:
            sample = df[c].iloc[0] if len(df) else None
            if isinstance(sample, (list, tuple, np.ndarray)):
                say(f"  {c}: {df[c].dtype}, sequence of length {len(sample)}, first {_as_text(sample)}")
            else:
                say(f"  {c}: {df[c].dtype}, {df[c].nunique(dropna=False)} unique, first {_as_text(sample)}")
        except Exception as e:  # never stop on one odd column
            say(f"  {c}: could not describe ({e})")
    for c in df.columns:
        try:
            texts = df[c].map(_as_text)
            n = texts.nunique(dropna=False)
            if (LABEL_HINTS.search(c) and n <= 60) or n <= 30:
                say(f"  value counts for {c} ({n} distinct):")
                for v, cnt in texts.value_counts(dropna=False).head(60).items():
                    say(f"      {v}: {cnt}")
        except Exception as e:
            say(f"  value counts for {c}: skipped ({e})")


def read_any(path: Path):
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if path.suffix == ".json":
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return None


def inspect_armnetbench() -> None:
    say("")
    say("=" * 78)
    say("ARMNETBENCH (real SO-101 arm)")
    say("=" * 78)
    base = RAW / "armnetbench"
    files = [f for f in base.rglob("*") if f.is_file() and ".cache" not in f.parts and f.name != "keep.txt"]
    if not files:
        say("No files under data/raw/armnetbench/. Run scripts/download_data.py first.")
        return
    say(f"{len(files)} files. Folder tree (up to 80 entries):")
    for f in sorted(files)[:80]:
        say(f"  {f.relative_to(base).as_posix()}  ({f.stat().st_size / 1e6:.2f} MB)")

    say("")
    say("--- meta/ files ---")
    for f in sorted((base / "meta").rglob("*")) if (base / "meta").exists() else []:
        if not f.is_file():
            continue
        try:
            obj = read_any(f)
        except Exception as e:  # keep going on odd files
            say(f"{f.name}: could not read ({e})")
            continue
        if isinstance(obj, pd.DataFrame):
            describe_table(obj, f.relative_to(base).as_posix())
        elif obj is not None:
            say(f"[{f.relative_to(base).as_posix()}]")
            say(json.dumps(obj, indent=1, default=str)[:4000])
        say("")

    say("--- data/ files ---")
    parquet = sorted((base / "data").rglob("*.parquet")) if (base / "data").exists() else []
    say(f"{len(parquet)} parquet files under data/")
    if parquet:
        df = pd.read_parquet(parquet[0])
        describe_table(df.head(2000), parquet[0].relative_to(base).as_posix() + " (first 2000 rows)")
        total_rows, episodes = 0, set()
        ep_col = next((c for c in df.columns if c in ("episode_index", "episode_id", "episode")), None)
        for p in parquet:
            cols = [ep_col] if ep_col else None
            part = pd.read_parquet(p, columns=cols)
            total_rows += len(part)
            if ep_col:
                episodes.update(part[ep_col].unique().tolist())
        say(f"Total frames across data/: {total_rows}")
        if ep_col:
            say(f"Distinct episodes ({ep_col}): {len(episodes)}")


if __name__ == "__main__":
    inspect_robomimic()
    inspect_armnetbench()
    out = OUT / "data_structure.txt"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"\nSaved {out} and {OUT / 'robomimic_attempts.csv'}")
