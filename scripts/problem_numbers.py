"""Task 01 (Rasha): problem numbers from our own data, and the deployment bar in numbers.

Reads only the cleaned attempt lists from Task 01 (Christia) and the frozen config. Writes:
    reports/problem/in_data_figures.csv   failure rates and time lost per failure, from our data
    reports/problem/bar_by_cell.csv       the deployment bar as an operating point, for several cells
    reports/problem/real_time_after_alarm.png   how long real-arm failures kept running after 5 s
    reports/problem/deployment_bar.png    the pass region on the detection vs false-alarm plane

Usage (from the project folder, with the virtual environment active):
    python scripts/problem_numbers.py
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.costs import bar_operating_point, load_config  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "problem"
OUT.mkdir(parents=True, exist_ok=True)
ALARM_TIME_S = 5          # primary real-arm prediction time
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]   # validated categorical slots 1-3


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def in_data_figures(real: pd.DataFrame, sim: pd.DataFrame) -> pd.DataFrame:
    rows = []
    add = lambda m, v, src: rows.append({"metric": m, "value": v, "source": src})  # noqa: E731
    fail, ok = real[real.success == 0], real[real.success == 1]
    by_pol = 1 - real.groupby("policy_type").success.mean()
    by_task = 1 - real.groupby("task").success.mean()
    add("real arm: attempts kept", len(real), "armnetbench_episodes_clean.csv")
    add("real arm: failure rate", round(1 - real.success.mean(), 4), "armnetbench_episodes_clean.csv")
    add("real arm: failure rate, lowest policy", f"{by_pol.min():.3f} ({by_pol.idxmin()})", "per policy")
    add("real arm: failure rate, highest policy", f"{by_pol.max():.3f} ({by_pol.idxmax()})", "per policy")
    add("real arm: failure rate, lowest task", f"{by_task.min():.3f} ({by_task.idxmin()})", "per task")
    add("real arm: failure rate, highest task", f"{by_task.max():.3f} ({by_task.idxmax()})", "per task")
    add("real arm: tasks with no success at all", int((by_task == 1).sum()), "per task")
    add("real arm: success length, median s", ok.duration_s.median(), "cut at completion")
    add("real arm: failure length, median s", fail.duration_s.median(), "runs until the operator stops it")
    after = (fail.duration_s - ALARM_TIME_S).clip(lower=0)
    add(f"real arm: failure time after {ALARM_TIME_S} s, median s", after.median(), "time an alarm at 5 s could save")
    add(f"real arm: failure time after {ALARM_TIME_S} s, 25th pct s", after.quantile(0.25), "")
    add(f"real arm: failure time after {ALARM_TIME_S} s, 75th pct s", after.quantile(0.75), "")
    add(f"real arm: failures still running at {ALARM_TIME_S} s", round((fail.duration_s > ALARM_TIME_S).mean(), 4), "")
    add("simulator: attempts", len(sim), "robomimic_attempts_clean.csv")
    add("simulator: failure rate", round(1 - sim.success.mean(), 4), "robomimic_attempts_clean.csv")
    elig = sim[sim.within_policy_eligible == 1]
    add("simulator: failure rate, checkpoints 7-12 (0-based)", round(1 - elig.success.mean(), 4), "within-policy set")
    for k, v in sim.failure_type_estimate.value_counts().items():
        add(f"simulator: outcome type '{k}' (estimate)", int(v), "to be checked on 30 replays (Task 06)")
    return pd.DataFrame(rows)


def bar_by_cell(cfg: dict) -> pd.DataFrame:
    rows = []
    for rate in (150, 300, 600):
        for pi in cfg["reference_failure_rates"]:
            cell = replace(cfg["cell"], attempts_per_hour=rate, failure_rate=pi)
            op = bar_operating_point(cell, cfg["bar"])
            rows.append({"attempts_per_hour": rate, "failure_rate": pi,
                         "failures_per_shift": rate * cell.shift_hours * pi,
                         "max_false_alarm_rate": round(op["max_false_alarm_rate"], 4),
                         "min_detection_rate": round(op["min_detection_rate"], 4),
                         "reference_cell": rate == cfg["cell"].attempts_per_hour and pi == cfg["cell"].failure_rate})
    return pd.DataFrame(rows)


def plot_time_after(real: pd.DataFrame) -> None:
    fail = real[real.success == 0]
    after = (fail.duration_s - ALARM_TIME_S).clip(lower=0)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(after, bins=np.arange(0, after.max() + 2, 2), color=SERIES[0], edgecolor="white", linewidth=1)
    med = after.median()
    ax.axvline(med, color=INK, lw=1.2, ls="--")
    ax.text(med + 0.8, ax.get_ylim()[1] * 0.9, f"median {med:.1f} s", color=INK, fontsize=9)
    ax.set_xlabel(f"seconds a failed attempt kept running after {ALARM_TIME_S} s (operator stopped it)")
    ax.set_ylabel("failed attempts")
    ax.set_title(f"Real arm: time an alarm at {ALARM_TIME_S} s could save per failure "
                 f"(n = {len(fail)}), before any reset", fontsize=10, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "real_time_after_alarm.png", dpi=130)
    plt.close(fig)


def plot_bar(cfg: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for color, pi in zip(SERIES, cfg["reference_failure_rates"]):
        cell = replace(cfg["cell"], failure_rate=pi)
        op = bar_operating_point(cell, cfg["bar"])
        x, y = op["max_false_alarm_rate"] * 100, op["min_detection_rate"] * 100
        ref = pi == cfg["cell"].failure_rate
        if ref:
            ax.fill_between([0, x], y, 100, color=color, alpha=0.10, lw=0)
        ax.plot([0, x, x], [y, y, 100], color=color, lw=2.5 if ref else 1.5,
                label=f"{pi:.0%} failures: ≤ {x:.1f}% FA, ≥ {y:.1f}% caught" + (" (ref.)" if ref else ""))
        ax.plot([x], [y], "o", color=color, ms=8, mec="white", mew=2)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", bbox_to_anchor=(0.645, 0.75), fontsize=8, frameon=False,
              labelcolor=INK, handlelength=1.5)
    ax.set_xlabel("false-alarm rate (% of successful attempts)")
    ax.set_ylabel("failures caught in time (%)")
    c, b = cfg["cell"], cfg["bar"]
    ax.set_title(f"Deployment bar: ≥ {b.min_resets_prevented_per_shift:.0f} resets prevented per shift, "
                 f"≤ {b.max_false_alarms_per_hour:.0f} false alarms per hour\n"
                 f"cell: {c.attempts_per_hour:.0f} attempts/h, {c.shift_hours:.0f} h shift; "
                 f"pass = up and to the left of the line", fontsize=9.5, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "deployment_bar.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    cfg = load_config()
    real = pd.read_csv(PROC / "armnetbench_episodes_clean.csv")
    sim = pd.read_csv(PROC / "robomimic_attempts_clean.csv")
    figs = in_data_figures(real, sim)
    figs.to_csv(OUT / "in_data_figures.csv", index=False)
    bars = bar_by_cell(cfg)
    bars.to_csv(OUT / "bar_by_cell.csv", index=False)
    plot_time_after(real)
    plot_bar(cfg)
    print(figs.to_string(index=False))
    print()
    print(bars.to_string(index=False))
