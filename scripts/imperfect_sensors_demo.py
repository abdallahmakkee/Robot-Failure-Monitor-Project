"""Task 02 (Rasha): show and check the imperfect-sensor wrapper on the real Can MG attempts.

No monitor is involved; this only checks that the corrupted inputs look as intended. Writes:
    reports/robustness/imperfect_sensors_check.csv     per setting: frames lost, position error, empty and stale steps
                                                       at each prediction time, over all 3,900 attempts
    reports/robustness/imperfect_sensors_example.png   one attempt: clean vs camera-like can height and distance

Usage (from the project folder, with the virtual environment active):
    python scripts/imperfect_sensors_demo.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.imperfect_sensors import (CAN_LAYOUT as L, corrupt_attempt, describe,  # noqa: E402
                                          load_settings, sweep_settings)

CAN_FILE = ROOT / "data" / "raw" / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5"
CLEAN = ROOT / "data" / "processed" / "robomimic_attempts_clean.csv"
OUT = ROOT / "reports" / "robustness"
OUT.mkdir(parents=True, exist_ok=True)
PRED_STEPS = [15, 30, 45, 60]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def load():
    with h5py.File(CAN_FILE, "r") as f:
        names = sorted(f["data"].keys(), key=lambda s: int(re.sub(r"\D", "", s)))
        get = lambda k: np.stack([f["data"][n]["obs"][k][()] for n in names])  # noqa: E731
        return names, get("object"), get("robot0_eef_pos"), get("robot0_eef_quat")


def check_row(label, factor, value, faults, names, obj, eef, eq):
    lost, err, rot, empty, age = [], [], [], {s: [] for s in PRED_STEPS}, {s: [] for s in PRED_STEPS}
    for i, n in enumerate(names):
        rn = corrupt_attempt(obj[i], eef[i], eq[i], faults, n, fill="nan")
        rh = corrupt_attempt(obj[i], eef[i], eq[i], faults, n, fill="hold")
        d = faults.delay_steps
        lost.append(1 - rn["fresh"][d:].mean())
        ok = rn["fresh"]
        if ok.any():
            # fresh frames show the can as it was d steps earlier, plus noise
            src = np.flatnonzero(ok) - d
            err.append(np.linalg.norm(rn["obj"][ok, L.pos] - obj[i][src, L.pos], axis=1))
            dot = np.abs(np.einsum("ij,ij->i", rn["obj"][ok, L.quat], obj[i][src, L.quat]))
            rot.append(np.degrees(2 * np.arccos(np.clip(dot, 0, 1))))
        for s in PRED_STEPS:
            empty[s].append(not rn["has_value"][s - 1])
            age[s].append(rh["age_steps"][s - 1])
    row = {"setting": label, "factor": factor, "value": value, "description": describe(faults),
           "frames_lost_share": np.mean(lost),
           "position_error_mm_median": 1000 * np.median(np.concatenate(err)) if err else np.nan,
           "rotation_error_deg_median": np.median(np.concatenate(rot)) if rot else np.nan}
    for s in PRED_STEPS:
        row[f"no_new_frame_at_step_{s}"] = np.mean(empty[s])
        row[f"mean_age_steps_at_step_{s}_hold"] = np.nanmean(age[s])
    return row


def plot_example(names, obj, eef, eq):
    clean = pd.read_csv(CLEAN)
    pick = clean[(clean.within_policy_eligible == 1) & (clean.failure_type_estimate == "lifted then dropped")]
    name = pick.demo.iloc[0]
    i = names.index(name)
    f = load_settings("realistic")
    rh = corrupt_attempt(obj[i], eef[i], eq[i], f, name, fill="hold")
    t = np.arange(obj.shape[1]) / f.control_hz
    rest = obj[i][0, L.pos][2]
    lost = ~rh["fresh"]
    true_dist = np.linalg.norm(obj[i][:, L.rel_pos], axis=1)
    true_dist[0] = np.nan                      # step 0's recorded relative pose is invalid in every attempt
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    for ax, true, cam, ylab in [
        (axes[0], obj[i][:, 9] - rest, rh["obj"][:, 9] - rest, "can height above start (m)"),
        (axes[1], true_dist, np.linalg.norm(rh["obj"][:, L.rel_pos], axis=1), "gripper-to-can distance (m)"),
    ]:
        ax.plot(t, true, color=BLUE, lw=2, label="simulator (exact)")
        ax.plot(t, cam, color=ORANGE, lw=1.5, label="camera-like (what the monitor sees)")
        ax.scatter(t[lost], np.full(lost.sum(), ax.get_ylim()[0]), marker="|", s=40, color=MUTED,
                   label="no new frame")
        for s in PRED_STEPS:
            ax.axvline(s / f.control_hz, color=MUTED, lw=0.6, ls="--")
        ax.set_ylabel(ylab, color=INK)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    axes[1].set_xlabel("time (s); dashed = prediction times", color=INK)
    axes[0].set_title(f"{name} (lifted then dropped), realistic setting, last frame held\n{describe(f)}",
                      fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "imperfect_sensors_example.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    if not CAN_FILE.exists():
        sys.exit("Can MG file missing: run python scripts/download_data.py first.")
    names, obj, eef, eq = load()
    rows = [check_row("clean", "-", "-", load_settings("clean"), names, obj, eef, eq),
            check_row("realistic", "-", "-", load_settings("realistic"), names, obj, eef, eq)]
    rows += [check_row("sweep", fac, v, s, names, obj, eef, eq) for fac, v, s in sweep_settings()]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "imperfect_sensors_check.csv", index=False, float_format="%.4f")
    plot_example(names, obj, eef, eq)
    print(df.drop(columns="description").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
