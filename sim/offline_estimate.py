"""Task 05 fallback (Rasha): OFFLINE ESTIMATE of picks per hour with stop-and-retry, from recorded attempts.

The plan's fallback if the live loop is not running by Nov 28 (E3: "replace it with the offline replay estimate,
labelled 'estimate' everywhere"). It uses the same frozen monitors and timeout as the live loop
(serving/loop_monitors.py; R0 at the step 95% of development successes are done by), so the two can be compared.

Per recorded attempt, the first try under a setup ends in one of three ways:
    pick         success with no alarm before it              time = first success step / 20 Hz
    unnoticed    failure with no alarm                         time = horizon / 20 Hz + manual reset
    stop         alarm (check at step 45, or the timeout step) time = alarm step / 20 Hz + stop time
"Time saved" is therefore the time the attempt had left after the alarm. A stop is followed by a retry, at most 2;
retries are assumed to behave like fresh first tries of the same policy under the same monitor (the plan: "retries
succeed at the policy's base rate"). With shares a, b, c and mean times ta, tb, tc of the three endings:
    expected picks per attempt   = a (1 + c + c^2)
    expected seconds per attempt = (a ta + b tb + c tc)(1 + c + c^2) + c^3 x reset     (a third stop calls a person)
Picks per hour = picks / seconds, with a bootstrap 95% interval over attempts (paired across setups).

Stop time: --stop-seconds (e.g. the median measured by the live loop, reports/closed_loop/stop_and_retry_*.md);
the table is also given for 0, 2 and 5 s.

Inputs:
    --recordings 'experiments/results/closed_loop/test_s*.hdf5'   our policy's recorded attempts (Abdallah's
                                                                 sim/record_attempts.sh, robomimic dataset format)
    --dataset-dev                                               pipeline check only: the development attempts of the
                                                                 Can dataset (the monitors were fitted on them, so the
                                                                 numbers are in-sample and never reported)
Output: reports/closed_loop/offline_estimate_<tag>.csv and .md. Run in the project environment:
    python serving/loop_monitors.py          (once)
    python sim/offline_estimate.py --recordings "experiments/results/closed_loop/test_s*.hdf5" --tag ours
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sim")]
from serving.loop_monitors import load as load_monitor  # noqa: E402
from stop_and_retry import HORIZON, HZ, MAX_RETRIES, RESET_SECONDS, timeout_step_from_dev  # noqa: E402

CFG = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))
SEED, N_BOOT = CFG["bootstrap"]["seed"], CFG["bootstrap"]["resamples"]
OUT = ROOT / "reports" / "closed_loop"
CAN_DATA = ROOT / "data" / "raw" / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5"
CHECK = 45
SETUPS = ("none", "timeout", "rule_R11", "M2_rf_full")


def read(f, keys):
    """Readings (first CHECK steps, 26 cheap + 7 object channels), first success step (-1 = none), length."""
    X, first, length = [], [], []
    for k in keys:
        g, o = f["data"][k], f["data"][k]["obs"]
        x = np.concatenate([o["robot0_eef_pos"][()], o["robot0_gripper_qpos"][()], o["robot0_joint_pos"][()],
                            o["robot0_joint_vel"][()], g["actions"][()], o["object"][:, 7:10], o["object"][:, 0:3],
                            np.linalg.norm(o["object"][:, 0:3], axis=1, keepdims=True)], axis=1)
        r = g["rewards"][()]
        first.append(int(np.argmax(r > 0)) if r.max() > 0 else -1)
        length.append(len(x))
        pad = np.full((max(CHECK, len(x)), x.shape[1]), np.nan)
        pad[:len(x)] = x
        X.append(pad[:CHECK])
    return np.array(X), np.array(first), np.array(length)


def load_recordings(pattern: str):
    parts = []
    for path in sorted(glob.glob(pattern)):
        with h5py.File(path, "r") as f:
            keys = sorted(f["data"], key=lambda s: int(s.split("_")[1]))
            parts.append(read(f, keys))
    if not parts:
        sys.exit(f"no recordings match {pattern}")
    return tuple(np.concatenate(p) for p in zip(*parts))


def load_dataset_dev():
    sp = pd.read_csv(ROOT / "data" / "splits" / "robomimic_splits.csv")
    keys = sp[sp.split == "dev"].demo.tolist()
    with h5py.File(CAN_DATA, "r") as f:
        return read(f, keys)


def endings(X, first, length, timeout_step) -> dict:
    """For each setup: per attempt ending (0 pick, 1 unnoticed, 2 stop) and its alarm step (stop only)."""
    n = len(first)
    succ = first >= 0
    running = (~succ | (first >= CHECK)) & (length >= CHECK)      # still going at the check
    out = {"none": np.where(succ, 0, 1), "none_step": np.full(n, -1)}
    stop_t = (~succ | (first >= timeout_step)) & (length > timeout_step)
    out["timeout"] = np.where(stop_t, 2, np.where(succ, 0, 1))
    out["timeout_step"] = np.where(stop_t, timeout_step, -1)
    for name in ("rule_R11", "M2_rf_full"):
        m = load_monitor(name)
        alarm = np.zeros(n, bool)
        for i in np.flatnonzero(running):
            alarm[i] = m.check(X[i], CHECK)["alarm"]
        out[name] = np.where(alarm, 2, np.where(succ, 0, 1))
        out[f"{name}_step"] = np.where(alarm, CHECK, -1)
    return out


def estimate(end, step, first, stop_s, idx=None) -> tuple[float, float]:
    """Expected picks and seconds per attempt with up to MAX_RETRIES retries (see the module docstring)."""
    if idx is not None:
        end, step, first = end[idx], step[idx], first[idx]
    a, b, c = (end == 0).mean(), (end == 1).mean(), (end == 2).mean()
    ta = ((first[end == 0] + 1) / HZ).mean() if a else 0.0
    tb = HORIZON / HZ + RESET_SECONDS
    tc = (step[end == 2] / HZ + stop_s).mean() if c else 0.0
    tries = sum(c ** j for j in range(MAX_RETRIES + 1))
    picks = a * tries
    secs = (a * ta + b * tb + c * tc) * tries + c ** (MAX_RETRIES + 1) * RESET_SECONDS
    return picks, secs


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--recordings", help="glob of recorded attempts (robomimic hdf5 format)")
    src.add_argument("--dataset-dev", action="store_true", help="pipeline check on the Can development attempts")
    ap.add_argument("--stop-seconds", type=float, default=2.0, help="stop + return-home time (measured, if known)")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or ("dataset_dev_check" if a.dataset_dev else "recordings")
    X, first, length = load_dataset_dev() if a.dataset_dev else load_recordings(a.recordings)
    t_step = timeout_step_from_dev()
    e = endings(X, first, length, t_step)
    n = len(first)
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    rows = []
    for stop_s in sorted({0.0, 2.0, 5.0, a.stop_seconds}):
        base = {s: estimate(e[s], e[f"{s}_step"], first, stop_s) for s in SETUPS}
        for s in SETUPS:
            p, sec = base[s]
            ph = [3600 * np.divide(*estimate(e[s], e[f"{s}_step"], first, stop_s, b)) for b in boots]
            dn = [3600 * (np.divide(*estimate(e[s], e[f"{s}_step"], first, stop_s, b))
                          - np.divide(*estimate(e["none"], e["none_step"], first, stop_s, b))) for b in boots]
            rows.append({"stop_seconds": stop_s, "setup": s, "picks_per_hour": 3600 * p / sec,
                         "ci_low": np.percentile(ph, 2.5), "ci_high": np.percentile(ph, 97.5),
                         "minus_none": 3600 * (p / sec - base["none"][0] / base["none"][1]),
                         "minus_none_ci_low": np.percentile(dn, 2.5), "minus_none_ci_high": np.percentile(dn, 97.5),
                         "first_try_picks": int((e[s] == 0).sum()), "first_try_unnoticed_failures": int((e[s] == 1).sum()),
                         "first_try_stops": int((e[s] == 2).sum()),
                         "stops_on_failures": int(((e[s] == 2) & (first < 0)).sum()),
                         "stops_on_would_be_successes": int(((e[s] == 2) & (first >= 0)).sum())})
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"offline_estimate_{tag}.csv", index=False, float_format="%.3f")
    head = t[t.stop_seconds == a.stop_seconds].drop(columns="stop_seconds")
    lines = ["| " + " | ".join(head.columns) + " |", "|" + "---|" * len(head.columns)]
    lines += ["| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + " |"
              for r in head.itertuples(index=False)]
    note = ("**PIPELINE CHECK ONLY: development attempts the monitors were fitted on (in-sample). Never report.**\n"
            if a.dataset_dev else "")
    text = [f"# ESTIMATE (offline, not the live loop): picks per hour with stop-and-retry, `{tag}`\n", note,
            f"{n} recorded attempts ({(first < 0).mean():.1%} failures). Check at step {CHECK} (2.25 s); timeout at "
            f"step {t_step}; up to {MAX_RETRIES} retries, assumed to succeed at the policy's base rate; stop time "
            f"{a.stop_seconds} s; manual reset {RESET_SECONDS} s. Frozen monitors, nothing fitted on these attempts.\n",
            "\n".join(lines), f"\n\nThe same for stop times of 0, 2 and 5 s: `offline_estimate_{tag}.csv`."]
    (OUT / f"offline_estimate_{tag}.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
