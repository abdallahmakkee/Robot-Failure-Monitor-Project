"""Frozen splits and data card (Checklist: Abdallah 03, taken over by Christia on Nov 25; Abdallah checks it).

Reads only the cleaned attempt lists from task 01 (data/processed/). No model or rule result is used, so the
lockbox choice cannot be tuned to favour any method.

Rules (Tab 1, section 7, and Abdallah's Nov 25 decision on PR #1):
    Simulator (RoboMimic Can MG)
        - checkpoints 0 to 6: "excluded" (0 to 3 successes in 300; they cannot teach the monitor anything)
        - lockbox: whole checkpoints 8 and 11 (one weak, one strong robot), plus 20% of the attempts of each
          development checkpoint (7, 9, 10, 12), drawn at random within each checkpoint and outcome so the
          success rate is kept
        - dev: the other 80% of checkpoints 7, 9, 10, 12
    Real arm (ArmNetBench, cleaned list: no teleoperated or "suboptimal" attempts)
        - lockbox: 2 whole policies. Rule, fixed before any model exists: rank the 7 policies by success rate;
          among those with at least 15 successes and 15 failures (so detection and false alarms can both be
          measured), draw one at random from the weaker half and one from the stronger half. Same idea as the
          simulator lockbox (one weak, one strong robot), and the random draw keeps us from picking by hand.
        - dev: the other 5 policies
    All random draws use the bootstrap seed in configs/costs_and_bar.json (490).

Fold columns (only for dev rows; empty otherwise):
    fold_unseen      the held-out checkpoint or policy for leave-one-out (the main protocol)
    fold_task        real arm only: the held-out task for leave-one-task-out (E19, "does it work on a task it
                     has never seen?"; added Nov 25 at Abdallah's request; the split itself is unchanged)
    fold_within_s0, fold_within_s1, fold_within_s2
                     5-fold stratified folds inside each checkpoint or policy with >= 15 of each outcome,
                     three seeds (E4, within-policy upper bound); empty where a group is too small

Writes:
    data/splits/robomimic_splits.csv      demo, checkpoint, success, split, fold_unseen, fold_within_s0..s2
    data/splits/armnetbench_splits.csv    episode_index, policy_type, task, success, split, fold_unseen, fold_task, fold_within_s0..s2
    reports/data_card.md                  counts per split, checkpoint, policy and task; the rules above; SHA-256 of both files
    data/splits/SHA256SUMS                checksums used by tests/test_splits.py to detect any later change

data/ is in .gitignore, so commit the split files with: git add -f data/splits

Usage (project folder, virtual environment active):
    python scripts/make_splits.py            writes the files (refuses to overwrite frozen splits)
    python scripts/make_splits.py --check    rebuilds in memory and confirms the committed files are identical
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
CARD = ROOT / "reports" / "data_card.md"
SEED = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))["bootstrap"]["seed"]

CAN_USED = [7, 8, 9, 10, 11, 12]
CAN_LOCKBOX = [8, 11]
CAN_HOLDOUT_SHARE = 0.20
MIN_EACH = 15          # minimum successes and failures for a group to be usable for both detection and false alarms
WITHIN_SEEDS = [0, 1, 2]


def within_folds(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    for s in WITHIN_SEEDS:
        col = f"fold_within_s{s}"
        df[col] = pd.array([pd.NA] * len(df), dtype="Int64")
        for _, d in df[df.split == "dev"].groupby(group_col):
            n_succ = int(d.success.sum())
            if n_succ < MIN_EACH or len(d) - n_succ < MIN_EACH:
                continue
            skf = StratifiedKFold(5, shuffle=True, random_state=SEED + s)
            for k, (_, te) in enumerate(skf.split(d, d.success)):
                df.loc[d.index[te], col] = k
    return df


def can_splits() -> pd.DataFrame:
    df = pd.read_csv(PROC / "robomimic_attempts_clean.csv")[["demo", "checkpoint", "success"]].copy()
    df["split"] = "excluded"
    df.loc[df.checkpoint.isin(CAN_LOCKBOX), "split"] = "lockbox"
    rng = np.random.default_rng(SEED)
    for ck in sorted(set(CAN_USED) - set(CAN_LOCKBOX)):
        for outcome in (0, 1):                       # keep each checkpoint's success rate in both parts
            idx = df.index[(df.checkpoint == ck) & (df.success == outcome)].to_numpy()
            hold = rng.choice(idx, size=int(round(CAN_HOLDOUT_SHARE * len(idx))), replace=False)
            df.loc[idx, "split"] = "dev"
            df.loc[hold, "split"] = "lockbox"
    df["fold_unseen"] = df.checkpoint.where(df.split == "dev").astype("Int64")
    return within_folds(df, "checkpoint")


def real_lockbox_policies(df: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    s = df.groupby("policy_type").success.agg(successes="sum", attempts="size")
    s["failures"] = s.attempts - s.successes
    s["success_rate"] = s.successes / s.attempts
    s = s.sort_values(["success_rate", "attempts"])          # ties broken by size, then name (stable)
    half = len(s) // 2
    s["half"] = ["weaker"] * half + (["middle"] if len(s) % 2 else []) + ["stronger"] * half
    s["eligible"] = (s.successes >= MIN_EACH) & (s.failures >= MIN_EACH)
    rng = np.random.default_rng(SEED)
    picks = []
    for h in ("weaker", "stronger"):
        pool = sorted(s.index[(s.half == h) & s.eligible])
        if not pool:
            sys.exit(f"No eligible policy in the {h} half; the rule needs revisiting with the team.")
        picks.append(str(rng.choice(pool)))
    s["lockbox"] = s.index.isin(picks)
    return picks, s


def real_splits() -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    df = pd.read_csv(PROC / "armnetbench_episodes_clean.csv")[["episode_index", "policy_type", "task", "success"]].copy()
    picks, table = real_lockbox_policies(df)
    df["split"] = np.where(df.policy_type.isin(picks), "lockbox", "dev")
    df["fold_unseen"] = df.policy_type.where(df.split == "dev")
    df["fold_task"] = df.task.where(df.split == "dev")         # leave-one-task-out (E19), dev rows only
    return within_folds(df, "policy_type"), picks, table


def task_fold_notes(real: pd.DataFrame) -> list[str]:
    """Which held-out-task folds can measure what, computed from the data, never typed by hand."""
    c = counts(real[real.split == "dev"], ["task"])
    notes = []
    for r in c.itertuples(index=False):
        if r.successes == 0:
            notes.append(f"- `{r.task}`: 0 successes in development ({r.attempts} failures), so this fold measures "
                         "detection only; it has no successes to raise a false alarm on.")
        elif r.failures == 0:
            notes.append(f"- `{r.task}`: 0 failures in development, so this fold measures false alarms only.")
        elif min(r.successes, r.failures) < MIN_EACH:
            notes.append(f"- `{r.task}`: only {r.successes} successes and {r.failures} failures in development; "
                         "its fold result will have a very wide interval.")
    return notes or ["- Every task has enough successes and failures in development to measure both."]


def csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def counts(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    c = df.groupby(by).success.agg(attempts="size", successes="sum").reset_index()
    c["failures"] = c.attempts - c.successes
    c["success_rate"] = (c.successes / c.attempts).round(3)
    return c


def md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def split_limitations(can: pd.DataFrame, real: pd.DataFrame, ptable: pd.DataFrame) -> list[str]:
    """How much data the lockbox takes, computed from the split files (added Nov 27; the split itself is unchanged)."""
    r_lb, r_all = int((real.split == "lockbox").sum()), len(real)
    c_used = can[can.split != "excluded"]
    c_lb = int((c_used.split == "lockbox").sum())
    big = ptable.attempts.idxmax()
    return [
        f"- Real arm: the lockbox holds {r_lb:,} of {r_all:,} attempts ({r_lb / r_all:.0%}). It takes 2 whole policies of 7, "
        f"and one of them, {big}, is the largest policy ({int(ptable.attempts.max())} attempts). Development keeps 5 policies, "
        "so leave-one-policy-out has only 5 folds and the development intervals are wide.",
        f"- Simulator: the lockbox holds {c_lb:,} of the {len(c_used):,} attempts of checkpoints 7 to 12 "
        f"({c_lb / len(c_used):.0%}): 2 whole checkpoints plus {CAN_HOLDOUT_SHARE:.0%} of the other four.",
        "- Kept as built (team decision, Nov 27): the split was frozen and fingerprinted before any result, and resizing it "
        "after seeing development results would break that freeze. A smaller lockbox would leave more development data "
        "but give a weaker final test.\n",
    ]


def data_card(can: pd.DataFrame, real: pd.DataFrame, picks: list[str], ptable: pd.DataFrame, sums: dict) -> str:
    t = ptable.reset_index()[["policy_type", "attempts", "successes", "failures", "success_rate", "half", "eligible", "lockbox"]]
    t["success_rate"] = t.success_rate.round(3)
    return "\n".join([
        "# Data card: frozen splits\n",
        "Made by `scripts/make_splits.py` from the task 01 cleaned lists. Nothing in this card is typed by hand. "
        f"Random seed {SEED} (configs/costs_and_bar.json). Do not change the split files after the sign-off: "
        "`tests/test_splits.py` fails if their checksums change.\n",
        "## Simulator: RoboMimic Can MG (recorded in a simulator by the RoboMimic authors)\n",
        "- 3,900 attempts, 13 checkpoints of one learning policy (0-based numbering, 300 each), 150 steps (7.5 s) at 20 Hz.",
        "- Checkpoints 0 to 6 are excluded: 0 to 3 successes in 300 each, so they cannot teach the monitor anything and "
        "would make it look good just for spotting a robot that never lifts the can.",
        f"- Lockbox: whole checkpoints {CAN_LOCKBOX} (one weak, one strong robot) plus {CAN_HOLDOUT_SHARE:.0%} of each development "
        "checkpoint, drawn within checkpoint and outcome. Opened once, on Nov 30 (moved from Dec 1 by a dated note in the analysis plan).",
        "- Development: the remaining attempts of checkpoints 7, 9, 10, 12; models are compared by leaving one checkpoint out.\n",
        md(counts(can, ["split"])), "", md(counts(can[can.split != "excluded"], ["checkpoint", "split"])), "",
        "## Real arm: ArmNetBench v0.1 (SO-101)\n",
        "- 2,499 recorded episodes; task 01 removed 400 teleoperated human demonstrations and 52 'suboptimal' attempts, "
        "leaving 2,047 robot-policy attempts from 7 policies on 8 tasks, 20 Hz.",
        "- Attempt length gives the outcome away (failures run until stopped), so every model sees fixed early prefixes only.",
        "- The 'Push the Displayport cable' task has no successes: no per-task threshold or false-alarm rate there.",
        f"- Lockbox: 2 whole policies, {picks}. Rule, fixed before any model exists: rank the policies by success rate; among "
        f"those with at least {MIN_EACH} successes and {MIN_EACH} failures, draw one at random from the weaker half and one from "
        "the stronger half (seed above). Opened once, on Nov 30 (moved from Dec 1 by a dated note in the analysis plan).",
        "- Development: the other 5 policies; models are compared by leaving one policy out.\n",
        md(t), "", md(counts(real, ["split"])), "", md(counts(real, ["task", "split"])), "",
        "## Fold columns\n",
        "- `fold_unseen`: the held-out checkpoint or policy (main protocol, development rows only).",
        "- `fold_task` (real arm only): the held-out task for leave-one-task-out (E19), development rows only. Added "
        "Nov 25 at Abdallah's request; it adds a column and changes no row's split. What each task's fold can measure:",
        *task_fold_notes(real),
        f"- `fold_within_s0..s2`: 5-fold stratified folds inside each checkpoint or policy with at least {MIN_EACH} of each outcome, "
        "three seeds (E4 within-policy upper bound). Empty where a group is too small.\n",
        "## Limitations of the split\n",
        *split_limitations(can, real, ptable),
        "## Checksums (SHA-256)\n",
        *[f"- `{k}`: `{v}`" for k, v in sums.items()],
        "",
        "Checked by: Abdallah (Nov 25: rebuilt identical files, tests pass; PR #4 merged Nov 26).",
    ])


def build():
    can = can_splits()
    real, picks, ptable = real_splits()
    files = {"robomimic_splits.csv": csv_bytes(can), "armnetbench_splits.csv": csv_bytes(real)}
    sums = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    return can, real, picks, ptable, files, sums


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="confirm the committed split files are what this script makes")
    ap.add_argument("--force", action="store_true", help="overwrite existing split files (only before the sign-off)")
    ap.add_argument("--card", action="store_true",
                    help="rewrite only reports/data_card.md; refuses unless the split files are identical to a fresh rebuild")
    a = ap.parse_args()
    can, real, picks, ptable, files, sums = build()
    if a.check:
        bad = [k for k, v in files.items() if not (SPLITS / k).exists() or (SPLITS / k).read_bytes() != v]
        print("Split files identical to a fresh rebuild." if not bad else f"DIFFERENT from a fresh rebuild: {bad}")
        sys.exit(1 if bad else 0)
    if a.card:
        bad = [k for k, v in files.items() if not (SPLITS / k).exists() or (SPLITS / k).read_bytes() != v]
        if bad:
            sys.exit(f"Refusing: split files differ from a fresh rebuild: {bad}")
        CARD.write_text(data_card(can, real, picks, ptable, sums), encoding="utf-8")
        print(f"Split files unchanged (identical to a fresh rebuild). Rewrote {CARD} only.")
        return
    if any((SPLITS / k).exists() for k in files) and not a.force:
        sys.exit("Split files already exist. They are frozen; use --check to verify them, or --force before the sign-off.")
    SPLITS.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        (SPLITS / k).write_bytes(v)
    (SPLITS / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()), encoding="utf-8")
    CARD.parent.mkdir(parents=True, exist_ok=True)
    CARD.write_text(data_card(can, real, picks, ptable, sums), encoding="utf-8")
    print(f"Simulator: {counts(can, ['split']).to_string(index=False)}\n")
    print(f"Real arm lockbox policies: {picks}")
    print(f"{counts(real, ['split']).to_string(index=False)}\n")
    print(f"Wrote {SPLITS} and {CARD}. Commit with: git add -f data/splits reports/data_card.md")


if __name__ == "__main__":
    main()
