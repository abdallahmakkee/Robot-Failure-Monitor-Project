"""Task 01 (Christia): data cleaning and EDA for both datasets.

Reads raw data only, never edits it. Writes:
    data/processed/robomimic_attempts_clean.csv   one row per simulator attempt, with labels and failure type
    data/processed/armnetbench_episodes_clean.csv one row per kept real-arm attempt
    reports/eda/cleaning_log.csv                  every filtering step with counts before and after
    reports/eda/quality_checks.csv                every data-quality check and its result
    reports/eda/*.png                             EDA figures
    reports/eda/eda_summary.md                    summary for Abdallah (splits, data card) and Rasha (problem numbers)

Usage (from the project folder, with the virtual environment active):
    python scripts/clean_eda.py
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CAN_FILE = RAW / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "eda"
PROC.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

ATTEMPTS_PER_CHECKPOINT = 300   # RoboMimic MG: 13 checkpoints x 300, stored in order
SIM_HZ = 20
REAL_HZ = 20
REAL_PREFIX_S = [2, 4, 5, 6, 8]  # prediction times used in the plan (seconds)
SIM_PREFIX_STEPS = [15, 30, 45, 60]

checks: list[dict] = []
cleaning: list[dict] = []
summary: list[str] = []


def check(dataset: str, name: str, passed: bool, detail: str) -> None:
    checks.append({"dataset": dataset, "check": name, "passed": bool(passed), "detail": detail})
    print(f"[{'OK ' if passed else 'FLAG'}] {dataset}: {name} - {detail}")


def log_step(dataset: str, step: str, before: int, after: int, note: str = "") -> None:
    cleaning.append({"dataset": dataset, "step": step, "before": before, "after": after,
                     "removed": before - after, "note": note})
    print(f"[clean] {dataset}: {step}: {before} -> {after} ({note})")


def savefig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


def band_plot(ax, t, arrays_by_label: dict, title: str, ylabel: str, xlabel: str) -> None:
    colors = {"success": "#1b7f3b", "failure": "#c0392b"}
    for label, arr in arrays_by_label.items():
        if len(arr) == 0:
            continue
        med = np.nanmedian(arr, axis=0)
        lo, hi = np.nanpercentile(arr, 25, axis=0), np.nanpercentile(arr, 75, axis=0)
        ax.plot(t, med, color=colors.get(label, None), label=f"{label} (n={len(arr)}), median")
        ax.fill_between(t, lo, hi, color=colors.get(label, None), alpha=0.2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)


# =========================================================================== RoboMimic
def load_robomimic() -> dict:
    import h5py

    path = CAN_FILE   # by exact path: the folder can also hold Lift and Can-PH files, and rglob order differs by OS
    out = {k: [] for k in ["demo", "obj", "eef_pos", "eef_quat", "eef_quat_site", "grip", "grip_vel",
                           "joint_pos", "joint_vel", "actions", "rewards", "dones"]}
    with h5py.File(path, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda s: int(re.sub(r"\D", "", s)))
        for d in demos:
            g = f["data"][d]
            o = g["obs"]
            out["demo"].append(d)
            out["obj"].append(o["object"][()])
            out["eef_pos"].append(o["robot0_eef_pos"][()])
            out["eef_quat"].append(o["robot0_eef_quat"][()])
            out["eef_quat_site"].append(o["robot0_eef_quat_site"][()])
            out["grip"].append(o["robot0_gripper_qpos"][()])
            out["grip_vel"].append(o["robot0_gripper_qvel"][()])
            out["joint_pos"].append(o["robot0_joint_pos"][()])
            out["joint_vel"].append(o["robot0_joint_vel"][()])
            out["actions"].append(g["actions"][()])
            out["rewards"].append(g["rewards"][()])
            out["dones"].append(g["dones"][()])
    lengths = {len(a) for a in out["actions"]}
    if len(lengths) == 1:
        for k in out:
            if k != "demo":
                out[k] = np.stack(out[k])
    return out


def find_can_slices(obj: np.ndarray) -> tuple[slice, slice, str]:
    """The 14 object values are two (position, quaternion) pairs. The absolute can position is the
    pair whose height at step 0 sits on the table (about 0.86 m). Decided from the data and reported."""
    z0_a = np.median(obj[:, 0, 2])
    z0_b = np.median(obj[:, 0, 9])
    if abs(z0_b - 0.86) < abs(z0_a - 0.86):
        return slice(7, 10), slice(10, 14), f"can position = object[7:10] (median start height {z0_b:.3f} m); object[0:7] is the relative pose"
    return slice(0, 3), slice(3, 7), f"can position = object[0:3] (median start height {z0_a:.3f} m); object[7:14] is the relative pose"


def failure_type(can_z: np.ndarray, success: bool, rest_z: float) -> str:
    if success:
        return "success"
    lifted = can_z.max() > rest_z + 0.05
    if not lifted:
        return "never lifted"
    peak = int(can_z.argmax())
    if can_z[-1] < rest_z + 0.02 or can_z[peak:].min() < can_z.max() - 0.08:
        return "lifted then dropped"
    return "lifted, not placed"


def robomimic_section() -> pd.DataFrame | None:
    if not CAN_FILE.exists():
        print(f"RoboMimic Can file missing ({CAN_FILE}); skipping.")
        return None
    D = load_robomimic()
    n = len(D["demo"])
    ds = "robomimic"

    # ---------- quality checks
    check(ds, "all attempts present", n == 3900, f"{n} attempts")
    lengths = D["actions"].shape[1] if isinstance(D["actions"], np.ndarray) else None
    check(ds, "equal attempt length", lengths == 150, f"all attempts are {lengths} steps, so length cannot leak the outcome")
    arrays = {k: D[k] for k in ["obj", "eef_pos", "eef_quat", "grip", "joint_pos", "joint_vel", "actions"]}
    nan_counts = {k: int(np.isnan(v).sum()) for k, v in arrays.items()}
    check(ds, "no missing values", sum(nan_counts.values()) == 0, f"NaN counts {nan_counts}")
    const = []
    for k, v in arrays.items():
        flat = v.reshape(-1, v.shape[-1])
        const += [f"{k}[{j}]" for j in range(flat.shape[1]) if np.nanstd(flat[:, j]) < 1e-9]
    check(ds, "no constant columns", not const, f"constant: {const or 'none'}")
    hashes = [hashlib.md5(a.tobytes()).hexdigest() for a in D["actions"]]
    dup = n - len(set(hashes))
    check(ds, "no duplicate attempts", dup == 0, f"{dup} attempts with identical action sequences")

    q = D["eef_quat"]
    flips = (np.einsum("ntk,ntk->nt", q[:, 1:], q[:, :-1]) < 0).sum()
    check(ds, "end-effector quaternion sign flips", True,
          f"{int(flips)} step-to-step sign flips; features use a sign-consistent quaternion")
    rel = np.abs(np.abs(np.einsum("ntk,ntk->nt", D["eef_quat"], D["eef_quat_site"].astype(float))))
    check(ds, "eef_quat vs eef_quat_site", True,
          f"median |dot| = {np.median(rel):.3f} (1.0 = same rotation); site quaternion kept out of features to avoid duplication")

    pos_sl, quat_sl, note = find_can_slices(D["obj"])
    check(ds, "object-state layout", True, note)
    can_pos = D["obj"][:, :, pos_sl]
    rest_z = float(np.median(can_pos[:, 0, 2]))

    # ---------- labels
    rew = D["rewards"]
    success = (rew > 0).any(axis=1)
    first = np.where(success, (rew > 0).argmax(axis=1), -1)
    ckpt = np.arange(n) // ATTEMPTS_PER_CHECKPOINT
    can_z = can_pos[:, :, 2]
    ftype = [failure_type(can_z[i], bool(success[i]), rest_z) for i in range(n)]
    grip_open = D["grip"][:, :, 0] - D["grip"][:, :, 1]
    dist = np.linalg.norm(D["eef_pos"] - can_pos, axis=2)

    df = pd.DataFrame({
        "demo": D["demo"], "order_index": np.arange(n), "checkpoint": ckpt,
        "success": success.astype(int), "first_success_step": first,
        "failure_type_estimate": ftype,
        "can_max_lift_m": (can_z.max(axis=1) - rest_z).round(4),
    })
    for s in SIM_PREFIX_STEPS:
        df[f"done_by_step_{s}"] = ((first >= 0) & (first < s)).astype(int)

    # ---------- cleaning (no rows removed for the simulator; rules applied per prediction time)
    log_step(ds, "raw attempts", n, n, "13 checkpoints x 300")
    mixed = df.groupby("checkpoint").success.agg(["sum", "size"])
    usable = mixed[(mixed["sum"] >= 15) & (mixed["size"] - mixed["sum"] >= 15)].index.tolist()
    df["within_policy_eligible"] = df.checkpoint.isin(usable).astype(int)
    log_step(ds, "checkpoints with >=15 successes and >=15 failures (within-policy tests)",
             n, int(df.within_policy_eligible.sum()), f"checkpoints {usable}")
    for s in SIM_PREFIX_STEPS:
        log_step(ds, f"attempts still running at step {s} (eligible for a prediction there)",
                 n, int((df[f'done_by_step_{s}'] == 0).sum()), "already-successful attempts are excluded at that step")
    df.to_csv(PROC / "robomimic_attempts_clean.csv", index=False, lineterminator="\n")   # LF on every OS, so the bytes match the repo

    # ---------- figures
    by = df.groupby("checkpoint").success.mean() * 100
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(by.index, by.values, color="#34495e")
    ax.set_xlabel("checkpoint (training snapshot)")
    ax.set_ylabel("success rate (%)")
    ax.set_title("Simulator (Can MG): success rate per checkpoint")
    ax.set_xticks(by.index)
    savefig(fig, "sim_success_by_checkpoint.png")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(df.loc[df.success == 1, "first_success_step"], bins=30, color="#1b7f3b")
    for s in SIM_PREFIX_STEPS:
        ax.axvline(s, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("step of first success (20 steps = 1 s); dashed = prediction times")
    ax.set_ylabel("attempts")
    ax.set_title("Simulator: when successes happen")
    savefig(fig, "sim_success_timing.png")

    ct = pd.crosstab(df.checkpoint, df.failure_type_estimate)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="tab10")
    ax.set_xlabel("checkpoint")
    ax.set_ylabel("attempts")
    ax.set_title("Simulator: outcome and estimated failure type per checkpoint")
    ax.legend(fontsize=8)
    savefig(fig, "sim_failure_types.png")

    mask = df.within_policy_eligible.values == 1
    t = np.arange(can_z.shape[1]) / SIM_HZ
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (arr, title, yl) in zip(axes.ravel(), [
        (grip_open, "Gripper opening", "m"),
        (D["eef_pos"][:, :, 2], "End-effector height", "m"),
        (dist, "Gripper-to-can distance (object tracking)", "m"),
        (can_z - rest_z, "Can height above start (object tracking)", "m"),
    ]):
        band_plot(ax, t, {"success": arr[mask & success], "failure": arr[mask & ~success]},
                  title, yl, "time (s)")
        for s in SIM_PREFIX_STEPS:
            ax.axvline(s / SIM_HZ, color="grey", ls="--", lw=0.6)
    fig.suptitle("Simulator, checkpoints with mixed outcomes: median and middle 50%")
    savefig(fig, "sim_sensor_curves.png")

    summary.append("## Simulator: RoboMimic Can MG\n")
    summary.append(f"- {n} attempts, all {lengths} steps (7.5 s at 20 Hz); {int(success.sum())} successes ({success.mean():.1%}).")
    summary.append(f"- First success: earliest step {first[first >= 0].min()}, median {int(np.median(first[first >= 0]))}.")
    summary.append(f"- Checkpoints usable for within-policy tests (>=15 of each outcome): {usable}. Checkpoints 0-5 have no successes.")
    summary.append(f"- {note}.")
    vc = df.failure_type_estimate.value_counts()
    summary.append("- Estimated outcome types (from can height; checked in task 06 on 30 replays, see reports/task06/label_check.md): "
                   + ", ".join(f"{k}: {v}" for k, v in vc.items()) + ".")
    summary.append("")
    return df


# ========================================================================= ArmNetBench
def load_armnetbench() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = RAW / "armnetbench"
    meta_files = sorted((base / "meta" / "episodes").rglob("*.parquet"))
    cols = ["episode_index", "tasks", "length", "success", "success_class", "policy_repo_id", "policy_type"]
    ep = pd.concat([pd.read_parquet(p, columns=cols) for p in meta_files], ignore_index=True)
    ep["task"] = ep["tasks"].map(lambda v: list(v)[0] if len(v) else "")
    ep = ep.drop(columns="tasks")
    frames = pd.concat(
        [pd.read_parquet(p, columns=["episode_index", "frame_index", "timestamp", "observation.state",
                                     "action", "next.reward", "next.done"])
         for p in sorted((base / "data").rglob("*.parquet"))],
        ignore_index=True,
    )
    return ep, frames


JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def armnetbench_section() -> pd.DataFrame | None:
    if not any((RAW / "armnetbench").rglob("*.parquet")):
        print("ArmNetBench files missing; skipping.")
        return None
    ds = "armnetbench"
    ep, fr = load_armnetbench()
    fr = fr.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    state = np.stack(fr["observation.state"].to_numpy()).astype(float)
    action = np.stack(fr["action"].to_numpy()).astype(float)

    # ---------- quality checks
    check(ds, "episode count", len(ep) == 2499, f"{len(ep)} episodes in metadata")
    counts = fr.groupby("episode_index").size()
    mism = (counts.reindex(ep.episode_index).values != ep.length.values).sum()
    check(ds, "frames match metadata length", mism == 0, f"{int(mism)} episodes where frame count differs from 'length'")
    gaps = fr.groupby("episode_index").frame_index.apply(lambda s: (np.diff(s.values) != 1).sum()).sum()
    check(ds, "frames in order, no gaps", gaps == 0, f"{int(gaps)} out-of-order or missing frames")
    dt = fr.groupby("episode_index").timestamp.diff().dropna()
    check(ds, "steady 20 Hz timing", abs(dt.median() - 1 / REAL_HZ) < 1e-3,
          f"median step {dt.median():.4f} s, {int((dt.sub(1 / REAL_HZ).abs() > 0.01).sum())} irregular steps")
    check(ds, "no missing values", not (np.isnan(state).any() or np.isnan(action).any()),
          f"NaN in state: {int(np.isnan(state).sum())}, in action: {int(np.isnan(action).sum())}")
    const = [JOINTS[j] for j in range(6) if state[:, j].std() < 1e-9]
    check(ds, "no constant joints", not const, f"constant: {const or 'none'}")
    first40 = fr.groupby("episode_index").head(40)
    ep_hash = first40.groupby("episode_index")["observation.state"].apply(
        lambda s: hashlib.md5(np.stack(s.to_numpy()).astype(np.float32).tobytes()).hexdigest())
    dup = int(ep_hash.duplicated().sum())
    check(ds, "no duplicate episodes", dup == 0, f"{dup} episodes with identical first 2 s of joint data")
    rew_ep = fr.groupby("episode_index")["next.reward"].max()
    agree = (rew_ep.reindex(ep.episode_index).values > 0).astype(int) == ep.success.values
    check(ds, "success label matches reward", agree.all(), f"{int((~agree).sum())} episodes disagree")
    check(ds, "label consistency", True,
          str(pd.crosstab(ep.success_class, ep.success).to_dict()))

    # ---------- cleaning
    n0 = len(ep)
    log_step(ds, "raw episodes", n0, n0, "")
    keep = ep[ep.policy_type != "teleoperated"]
    log_step(ds, "remove teleoperated human demonstrations", n0, len(keep), "not robot-policy attempts")
    n1 = len(keep)
    keep = keep[keep.success_class != "suboptimal"]
    log_step(ds, "remove 'suboptimal' attempts", n1, len(keep), "neither a clean success nor a failure")
    if dup:
        dups = set(ep_hash[ep_hash.duplicated()].index)
        n2 = len(keep)
        keep = keep[~keep.episode_index.isin(dups)]
        log_step(ds, "remove duplicate episodes", n2, len(keep), "")
    keep = keep.copy()
    keep["duration_s"] = keep.length / REAL_HZ
    for s in REAL_PREFIX_S:
        keep[f"running_at_{s}s"] = (keep.length > s * REAL_HZ).astype(int)
        log_step(ds, f"attempts still running at {s} s (eligible for a prediction there)",
                 len(keep), int(keep[f"running_at_{s}s"].sum()), "attempts that already ended are dropped at that time")
    keep.to_csv(PROC / "armnetbench_episodes_clean.csv", index=False, lineterminator="\n")   # LF on every OS, so the bytes match the repo

    # ---------- figures
    piv = keep.groupby("policy_type").success.agg(["mean", "size"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(piv.index, piv["mean"] * 100, color="#34495e")
    for i, (m, s) in enumerate(zip(piv["mean"], piv["size"])):
        ax.text(m * 100 + 1, i, f"{m:.0%} of {s}", va="center", fontsize=8)
    ax.set_xlabel("success rate (%)")
    ax.set_title("Real arm: success rate per policy")
    savefig(fig, "real_success_by_policy.png")

    tab = keep.pivot_table(index="task", columns="policy_type", values="success", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = ax.imshow(tab.values * 100, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(tab.shape[1]))
    ax.set_xticklabels(tab.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(tab.shape[0]))
    ax.set_yticklabels([t[:55] for t in tab.index], fontsize=7)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="success rate (%)")
    ax.set_title("Real arm: success rate by task and policy")
    savefig(fig, "real_success_by_task_policy.png")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bins = np.linspace(0, keep.duration_s.max(), 40)
    for lab, col in [(1, "#1b7f3b"), (0, "#c0392b")]:
        ax.hist(keep.loc[keep.success == lab, "duration_s"], bins=bins, alpha=0.6, color=col,
                label="success" if lab else "failure")
    ax.set_xlabel("attempt length (s)")
    ax.set_ylabel("attempts")
    ax.set_title("Real arm: length differs by outcome, so only fixed early prefixes are used")
    ax.legend()
    savefig(fig, "real_length_by_outcome.png")

    kept_ids = set(keep.episode_index)
    sel = fr.episode_index.isin(kept_ids).values
    horizon = 8 * REAL_HZ
    ids = keep.episode_index.values
    lab = keep.set_index("episode_index").success
    start = fr.index[~fr.episode_index.duplicated()]
    start_of = dict(zip(fr.episode_index.values[start], start))
    def window(arr, eid):
        s = start_of[eid]
        L = int(counts[eid])
        w = np.full((horizon, arr.shape[1]), np.nan)
        m = min(L, horizon)
        w[:m] = arr[s:s + m]
        return w
    S = np.stack([window(state, e) for e in ids])
    A = np.stack([window(action, e) for e in ids])
    succ = lab.reindex(ids).values == 1
    t = np.arange(horizon) / REAL_HZ
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for j, ax in enumerate(axes.ravel()):
        band_plot(ax, t, {"success": S[succ, :, j], "failure": S[~succ, :, j]},
                  JOINTS[j], "position (dataset units)", "time (s)")
    fig.suptitle("Real arm, first 8 s, all tasks pooled: joint positions by outcome (median and middle 50%)")
    savefig(fig, "real_joint_curves.png")

    track = np.linalg.norm(A - S, axis=2)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    band_plot(ax, t, {"success": track[succ], "failure": track[~succ]},
              "Real arm: tracking error |command - position|", "dataset units", "time (s)")
    savefig(fig, "real_tracking_error.png")

    n_teleop = int((ep.policy_type == "teleoperated").sum())
    n_sub = int((ep.success_class == "suboptimal").sum())
    summary.append("## Real arm: ArmNetBench v0.1 (SO-101)\n")
    summary.append(f"- {len(ep)} episodes in the release; removed {n_teleop} teleoperated demonstrations and {n_sub} 'suboptimal' attempts; kept {len(keep)}.")
    summary.append(f"- Kept attempts: {int(keep.success.sum())} successes, {int((keep.success == 0).sum())} failures ({(keep.success == 0).mean():.1%} failures).")
    summary.append(f"- Policies: {', '.join(f'{k} ({v})' for k, v in keep.policy_type.value_counts().items())}.")
    summary.append(f"- Tasks: {keep.task.nunique()}; attempts per task and policy: median {int(keep.groupby(['task', 'policy_type']).size().median())}.")
    summary.append(f"- Length: successes median {keep.loc[keep.success == 1, 'duration_s'].median():.1f} s, failures median {keep.loc[keep.success == 0, 'duration_s'].median():.1f} s. Length leaks the outcome, so features use fixed early prefixes only.")
    summary.append("- Running at each prediction time: " + ", ".join(
        f"{s} s: {int(keep[f'running_at_{s}s'].sum())}" for s in REAL_PREFIX_S) + ".")
    summary.append("- Inputs available: 6 joint positions and 6 joint commands at 20 Hz; no object position (cheap tier only).")
    summary.append("")
    return keep


# ================================================================================ main
if __name__ == "__main__":
    sim = robomimic_section()
    real = armnetbench_section()
    pd.DataFrame(checks).to_csv(OUT / "quality_checks.csv", index=False, lineterminator="\n")   # LF on every OS, so the bytes match the repo
    pd.DataFrame(cleaning).to_csv(OUT / "cleaning_log.csv", index=False, lineterminator="\n")   # LF on every OS, so the bytes match the repo

    flagged = [c for c in checks if not c["passed"]]
    head = ["# Task 01: data cleaning and EDA summary\n",
            "Generated by `scripts/clean_eda.py` from the raw downloads; nothing in `data/raw/` is changed.\n",
            f"- Quality checks: {len(checks)} run, {len(flagged)} flagged (details in `quality_checks.csv`).",
            "- Every filtering step with counts: `cleaning_log.csv`.",
            "- Cleaned attempt lists: `data/processed/robomimic_attempts_clean.csv`, `data/processed/armnetbench_episodes_clean.csv`.",
            "- Figures: `reports/eda/*.png`.\n"]
    if flagged:
        head.append("**Flagged checks:**\n")
        head += [f"- {c['dataset']}: {c['check']} - {c['detail']}" for c in flagged]
        head.append("")
    handoff = ["## Hand-offs\n",
               "- **Abdallah (splits, data card):** use the cleaned lists above. Within-policy tests only on the simulator checkpoints listed; real-arm leave-one-policy-out over the 7 policies; drop attempts that already ended before each prediction time.",
               "- **Rasha (problem numbers):** failure rates per policy and task are in the figures and cleaned lists; estimated failure types were checked in task 06 (Rasha's setup, clips watched by Christia).\n"]
    (OUT / "eda_summary.md").write_text("\n".join(head + summary + handoff), encoding="utf-8")
    print(f"\nDone. Summary: {OUT / 'eda_summary.md'}")
