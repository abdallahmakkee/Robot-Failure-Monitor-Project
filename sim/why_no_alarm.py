"""Why did no monitor alarm in the Task 08 run? Checks made AFTER the run; they change nothing in it.

Uses development recordings and tuning seeds 9000-9019 only (never the comparison seeds, never the lockbox). Nothing is
fitted or re-thresholded. Three stages, because the models and the simulator live in different environments:

    1. project environment    python sim/why_no_alarm.py dev       frozen monitors on the 960 development recordings
    2. simulator environment  python sim/why_no_alarm.py sim --policy models/policy/bc_rnn_can_ph_epoch350.pth
                              (the API must be running: uvicorn serving.api:app --port 8000; about 10 minutes)
    3. project environment    python sim/why_no_alarm.py report    writes reports/closed_loop/why_no_alarm.md and .csv

What stage 2 does
    replay    16 development recordings per monitor (8 that should alarm, 8 that should not, drawn with seed 1) through
              the real loop and the API; decisions are compared with the offline ones
    restore   recorded simulator states are restored; fresh sensors are compared with the recorded readings
    policy    our policy on seeds 9000-9019: the FIRST try's risk for each monitor, and the first 45 readings as the loop
              reads them and as fresh sensors would give them for the same states
Raw output goes to experiments/results/why_no_alarm/ (git-ignored).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "sim")]
RAW = ROOT / "experiments" / "results" / "why_no_alarm"
REPORT = ROOT / "reports" / "closed_loop"
MONITORS = {"rule_R11": 26, "M2_rf_full": 33}      # readings per step
SEEDS, STEP = range(9000, 9020), 45                # tuning seeds only
GROUPS = {"joint angle (rad)": slice(5, 12), "joint velocity (rad/s)": slice(12, 19)}
SENSORS = {"gripper position": slice(0, 3), "gripper opening": slice(3, 5), "joint angles": slice(5, 12),
           "joint velocities": slice(12, 19), "can position": slice(26, 29)}


def dev_demos() -> list[str]:
    with open(ROOT / "data" / "splits" / "robomimic_splits.csv", newline="") as f:
        return [r["demo"] for r in csv.DictReader(f) if r["split"] == "dev"]


# ================================================================ stage 1: project environment
def stage_dev() -> None:
    import offline_estimate as oe
    from serving.loop_monitors import load

    X, first, _ = oe.load_dataset_dev()
    out = {"demo": np.array(dev_demos()), "X": np.asarray(X, dtype=float), "success": np.asarray(first) >= 0}
    for n, k in MONITORS.items():
        m = load(n)
        c = [m.check(x[:, :k], STEP) for x in X]
        out[n] = np.array([r["risk"] for r in c])
        out[n + "_threshold"] = c[0]["threshold"]
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez(RAW / "dev.npz", **out)
    print(len(X), "development recordings scored")


# ================================================================ stage 2: simulator environment
def offset_error(can, eef, quat, rel) -> list[tuple[float, float]]:
    """Per step (from 2): largest gap between the can-to-gripper offset and geometry, with the can's position of the
    previous step and of the current step. robosuite evaluates the offset before it refreshes the can's position."""
    import robosuite.utils.transform_utils as T

    return [tuple(float(np.abs(rel[t] - T.quat2mat(quat[t]).T @ (can[t - k] - eef[t])).max()) for k in (1, 0))
            for t in range(2, len(rel))]


def stage_sim(policy_path: str, url: str) -> None:
    import h5py
    import stop_and_retry as sr

    class Api(sr.Api):
        """Keeps the check and the readings of the FIRST session only (a retry opens a new one)."""

        def reset(self):
            self.first, self.sessions, self.rows = None, 0, []

        def start(self, *a):
            self.sessions += 1
            return super().start(*a)

        def step(self, sid, r):
            d = super().step(sid, r)
            if self.sessions == 1:
                self.rows.append(r)
                if d["checked_now"]:
                    self.first = d["latest_check"]
            return d

    api, D = Api(url), np.load(RAW / "dev.npz")
    res: dict = {"replay": [], "restore": {k: [] for k in SENSORS}, "policy": []}

    # ---- replay and restore: development recordings, no policy
    env, _ = sr.make_env(None)
    rp = sr.ReplayPolicy.__new__(sr.ReplayPolicy)       # not __init__: it draws from every recording, not only dev
    rp.i = rp.t = 0
    rng, retries, sr.MAX_RETRIES = np.random.default_rng(1), sr.MAX_RETRIES, 0
    stale: dict = {k: [] for k in GROUPS}
    lag: dict = {"recordings": [], "loop": []}
    with h5py.File(sr.CAN_DATA, "r") as f:
        g = f["data"]
        for n in MONITORS:
            r, thr = D[n], float(D[n + "_threshold"])
            pick = [int(i) for w in (r > thr, r <= thr) for i in rng.choice(np.flatnonzero(w), 8, replace=False)]
            demos = [str(D["demo"][i]) for i in pick]
            rp.demos = [(d, g[d]["states"][0], g[d]["actions"][()]) for d in demos]
            for k, (i, d) in enumerate(zip(pick, demos)):
                api.reset()
                row, _ = sr.attempt(env, rp, api, n, 9500 + k, k, 10**6)
                if api.first is None:
                    raise SystemExit(f"{d}: the replay ended before step {STEP}")
                live = np.array(api.rows[:STEP])
                res["replay"].append({"monitor": n, "demo": d, "offline": float(r[i]), "live": api.first["risk"],
                                      "threshold": thr, "offline_alarm": bool(r[i] > thr),
                                      "live_alarm": api.first["alarm"], "stops": row["stops"],
                                      "max_reading_diff": float(np.abs(live[1:] - D["X"][i][1:, :live.shape[1]]).max())})
        sr.MAX_RETRIES = retries
        for i in range(0, 400, 50):
            d = str(D["demo"][i])
            st, ac, rec = g[d]["states"][()], g[d]["actions"][()], D["X"][i]
            env.reset()
            for t in range(1, STEP):
                env.reset_to({"states": st[t]})
                x = np.array(sr.readings(env.env._get_observations(force_update=True), ac[t], True))
                for k, s in SENSORS.items():
                    res["restore"][k].append(float(np.abs(x[s] - rec[t, s]).max()))
            o = g[d]["obs"]
            lag["recordings"] += offset_error(o["object"][:STEP, 7:10], o["robot0_eef_pos"][:STEP],
                                              o["robot0_eef_quat"][:STEP], o["object"][:STEP, 0:3])
            env.reset()
            env.reset_to({"states": st[0]})
            seen = []
            for t in range(STEP):
                b = sr.raw_obs(env)
                seen.append((b["object-state"][7:10].copy(), b["robot0_eef_pos"].copy(), b["robot0_eef_quat"].copy(),
                             b["object-state"][0:3].copy()))
                env.step(ac[t])
                x = np.array(sr.readings(sr.raw_obs(env), ac[t], True))
                _, q, v, _ = sr.arm_indexes(env)
                truth = {"joint angle (rad)": env.env.sim.data.qpos[q], "joint velocity (rad/s)": env.env.sim.data.qvel[v]}
                for k, s in GROUPS.items():
                    stale[k].append(float(np.abs(x[s] - truth[k]).max()))
            lag["loop"] += offset_error(*(np.array(z) for z in zip(*seen)))
    res["offset"] = {k: {n: [float(np.median(v)), float(np.max(v))] for n, v in zip(("previous", "current"), zip(*e))}
                     for k, e in lag.items()}
    res["stale"] = {k: [float(np.median(v)), float(np.max(v))] for k, v in stale.items()}

    # ---- our policy, tuning seeds
    env, policy = sr.make_env(policy_path)
    live, fresh = [], []
    for k, seed in enumerate(SEEDS):
        e = {"seed": seed, "picked_no_monitor": bool(sr.attempt(env, policy, api, "none", seed, k, 10**6)[0]["picked"])}
        for n in MONITORS:
            api.reset()
            sr.attempt(env, policy, api, n, seed, k, 10**6)
            e[n] = api.first
        obs = sr.begin(env, policy, seed, k, sr.Disturbance({}))
        policy.start_episode()
        states, acts, a_live = [], [], []
        for _ in range(STEP):
            a = np.asarray(policy(ob=obs), dtype=float)
            states.append(np.array(env.env.sim.get_state().flatten()))
            acts.append(a)
            a_live.append(sr.readings(sr.raw_obs(env), a, True))
            obs, _, _, _ = env.step(a)
        e["same_as_loop"] = bool(np.array_equal(np.array(a_live), np.array(api.rows[:STEP])))
        a_fresh = []
        for s, a in zip(states, acts):                  # after the 45 steps, so reading them cannot change the run
            env.env.sim.set_state_from_flattened(s)
            env.env.sim.forward()
            a_fresh.append(sr.readings(env.env._get_observations(force_update=True), a, True))
        live.append(a_live)
        fresh.append(a_fresh)
        res["policy"].append(e)
        print(seed, flush=True)
    np.savez(RAW / "policy.npz", live=np.array(live), fresh=np.array(fresh))
    (RAW / "sim.json").write_text(json.dumps(res), encoding="utf-8")


# ================================================================ stage 3: project environment
def stage_report() -> None:
    import pandas as pd
    from serving.loop_monitors import load

    D, P = np.load(RAW / "dev.npz"), np.load(RAW / "policy.npz")
    S = json.loads((RAW / "sim.json").read_text(encoding="utf-8"))
    L = ["# Why did no monitor alarm in the Task 08 run?", "",
         "Checks made **after** the run; they change nothing in it, and no threshold was changed. Development recordings "
         "and tuning seeds 9000-9019 only (not the comparison seeds, not the lockbox). Code: `sim/why_no_alarm.py`.", "",
         "## 1. Can the loop raise alarms? (development recordings replayed through the loop and the API)", "",
         "| monitor | decisions equal to offline | alarms among them | largest risk change | largest reading change |",
         "|---|---|---|---|---|"]
    rp = pd.DataFrame(S["replay"])
    for n, g in rp.groupby("monitor", sort=False):
        assert (g.live_alarm == (g.stops > 0)).all()     # every API alarm stopped the robot
        L.append(f"| {n} | {(g.offline_alarm == g.live_alarm).sum()} of {len(g)} | {g.live_alarm.sum()} | "
                 f"{(g.offline - g.live).abs().max():.3f} | {g.max_reading_diff.max():.2f} |")
    L += ["", "Every alarm stopped the robot. A replay is not exact: only the recorded start state and commands are "
          "replayed (the likely cause is the arm controller's inner state, which is not recorded). R11 reads commands "
          "only.", "",
          "## 2. Are the sensors the same as in the recordings?", "",
          "Recorded states restored, fresh sensors against the recorded readings (8 recordings), largest difference: "
          + "; ".join(f"{k} {max(v):.5f}" for k, v in S["restore"].items()) + ".", "",
          "The can-to-gripper offset is left out above: the simulator computes it from the can's previous position and the "
          "gripper's current pose, which a restored state does not hold. Gap (m) to that formula, median and largest: "
          + "; ".join(f"{k} {v['previous'][0]:.5f}, {v['previous'][1]:.5f} (with the can's current position instead: "
                      f"{v['current'][0]:.5f}, {v['current'][1]:.5f})" for k, v in S["offset"].items()) + ".", "",
          "During a run the loop reads values sampled slightly earlier than the recordings' (median, largest difference "
          "from the simulator's true state): "
          + "; ".join(f"{k} {a:.4f}, {b:.4f}" for k, (a, b) in S["stale"].items()) + ".", ""]
    m, rows = load("M2_rf_full"), []
    for e, lv, fr in zip(S["policy"], P["live"], P["fresh"]):
        rows.append({"seed": e["seed"], "picked_no_monitor": e["picked_no_monitor"],
                     "repeat_identical": e["same_as_loop"],
                     "R11_risk": e["rule_R11"]["risk"], "R11_alarm": e["rule_R11"]["alarm"],
                     "M2_rf_risk": e["M2_rf_full"]["risk"], "M2_rf_alarm": e["M2_rf_full"]["alarm"],
                     "M2_rf_risk_rescored": m.check(lv, STEP)["risk"], "M2_rf_risk_fresh": m.check(fr, STEP)["risk"],
                     "M2_rf_alarm_fresh": m.check(fr, STEP)["alarm"]})
    t = pd.DataFrame(rows)
    L += [f"Our policy, seeds 9000-9019, M2_rf scored on fresh sensor values instead: the risk changes by at most "
          f"{(t.M2_rf_risk_rescored - t.M2_rf_risk_fresh).abs().max():.4f}; decisions changed: "
          f"{(t.M2_rf_alarm != t.M2_rf_alarm_fresh).sum()} of {len(t)}. Runs repeated exactly: "
          f"{t.repeat_identical.sum()} of {len(t)}.", "",
          "## 3. What do the monitors score on our policy? (first try, seeds 9000-9019)", "",
          "| monitor | threshold | failures | successes | alarms on failures | false alarms | "
          "development recordings: 5th, 50th, 95th percentile |", "|---|---|---|---|---|---|---|"]
    f = ~t.picked_no_monitor
    for n, c in (("rule_R11", "R11"), ("M2_rf_full", "M2_rf")):
        r, a = t[c + "_risk"], t[c + "_alarm"]
        fail, succ = (f"{x.min():.3f} to {x.max():.3f}" for x in (r[f], r[~f]))
        q = np.percentile(D[n], [5, 50, 95])
        L.append(f"| {c} | {float(D[n + '_threshold']):.3f} | {fail} | {succ} | {a[f].sum()} of {f.sum()} | "
                 f"{a[~f].sum()} of {(~f).sum()} | {q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f} |")
    L += ["", "Per seed: `why_no_alarm.csv`.", ""]
    (REPORT / "why_no_alarm.md").write_text("\n".join(L), encoding="utf-8")
    t.round(4).to_csv(REPORT / "why_no_alarm.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dev", "sim", "report"])
    ap.add_argument("--policy", default="models/policy/bc_rnn_can_ph_epoch350.pth")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    {"dev": stage_dev, "report": stage_report}.get(a.stage, lambda: stage_sim(a.policy, a.api))()
