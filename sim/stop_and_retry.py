"""Task 05 (Rasha): live stop-and-retry loop in the simulator, driven by the failure-monitor API.

Each attempt is one pick of the can, from a fresh seeded scene. While the robot policy runs, every simulator step
(20 Hz) sends that step's readings to the API (POST /session/{id}/step) and reads back the risk and the alarm.
On an alarm the robot stops, returns home and retries from the scene as it is now (the can is not put back), with a
fresh policy memory and a fresh API session. At most 2 retries; a third alarm stops the robot and calls a person.

    setups   none          no monitor
             rule_R11      the best simulator cheap rule (frozen on development data), served by the API
             M2_rf_full    the memo's frozen full-sensor model, served by the API; it also gets the can's position
                           from the simulator's object observations (E3 third note)
             timeout       R0: stop at the step 95% of development successes are done by (no API needed)
    stop     measured in the simulator: steps from the alarm until the arm is still (hold command), then until it
             is back at its start pose (gripper open, a joint-space move: see go_home). Stop time = both, in
             simulated seconds.
             The API's round trip per step is timed too (wall clock; must stay well under 50 ms for 20 Hz).
    time     every simulator step is 1/20 s; a try that is not stopped runs until success or the 400-step horizon;
             an attempt that ends without a pick needs a manual reset (reset_seconds, configs/costs_and_bar.json).
    outcome  successful picks per hour, with a bootstrap 95% interval over attempts (paired: same seeds for every
             setup), plus failures caught, needless stops, retries that rescued a pick, manual resets.

Disturbances (wider can start positions, action noise, a more slippery can, a small push) come from
configs/disturbances.json (Checklist task 06: tuned to about 10-20% failures with no monitor, then frozen and committed
before any monitor runs). They are drawn from the attempt's seed, so every setup meets the same disturbances.
--realtime paces the loop to 20 steps per wall-clock second, so the API is really asked 20 times per second.

Nothing is trained or tuned on these attempts: the monitors are frozen (analysis plan, E3 second and third notes).

Run (step by step, WSL/Linux: sim/STOP_AND_RETRY.md), from the project folder:
    1. API, project environment:   python serving/loop_monitors.py; uvicorn serving.api:app --port 8000
    2. loop, simulator environment:
       python sim/stop_and_retry.py --policy <checkpoint.pth> --attempts 200 --seed 3003
       python sim/stop_and_retry.py --replay 5        stand-in policy: replays recorded Can attempts from their
                                                      saved start states (pipeline check only, no checkpoint)
Outputs: experiments/results/stop_and_retry/attempts_<tag>.csv (one row per attempt and setup) and
stops_<tag>.csv (one row per stop); summarise with  python sim/stop_and_retry_summary.py --tag <tag>.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))
RESET_SECONDS = CFG["reference_cell"]["reset_seconds"]
CAN_DATA = ROOT / "data" / "raw" / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5"
OUT = ROOT / "experiments" / "results" / "stop_and_retry"
HZ, HORIZON, MAX_RETRIES = 20, 400, 2
STILL_SPEED = 0.01           # m/s: the arm counts as stopped below this end-effector speed
HOME_POS_TOL, HOME_ROT_TOL = 0.01, 0.1       # m, rad: back at the start pose
MAX_STOP_STEPS, MAX_HOME_STEPS = 40, 200     # 2 s and 10 s caps (a cap that is hit is recorded)
HOME_DQ, HOME_KP, HOME_ZETA = 0.05, 150.0, 1.0   # joint-space return home: rad per 1/20 s, PD gain, damping
SETUPS = ("none", "timeout", "rule_R11", "M2_rf_full")
API_SETUPS = ("rule_R11", "M2_rf_full")      # the setups the API decides for
DISTURBANCES = ROOT / "configs" / "disturbances.json"
LOW_DIM = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]


# ================================================================ API client (standard library only)
class Api:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.latency: list[float] = []

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(self.url + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())

    def health(self) -> dict:
        return self._call("GET", "/health")

    def start(self, monitor: str, note: str) -> str:
        return self._call("POST", "/session", {"dataset": "robomimic", "monitor": monitor, "note": note})["session_id"]

    def step(self, sid: str, readings: list[float]) -> dict:
        t = time.perf_counter()
        r = self._call("POST", f"/session/{sid}/step", {"readings": readings})
        self.latency.append(time.perf_counter() - t)
        return r

    def end(self, sid: str) -> None:
        self._call("DELETE", f"/session/{sid}")


# ================================================================ simulator
def make_env(policy_path: str | None):
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.obs_utils as ObsUtils

    if policy_path:
        policy, ckpt = FileUtils.policy_from_checkpoint(ckpt_path=policy_path, device="cpu", verbose=False)
        env, _ = FileUtils.env_from_checkpoint(ckpt_dict=ckpt, render=False, render_offscreen=False, verbose=False)
        return env, policy
    ObsUtils.initialize_obs_modality_mapping_from_dict({"low_dim": LOW_DIM})
    meta = FileUtils.get_env_metadata_from_dataset(dataset_path=str(CAN_DATA))
    env = EnvUtils.create_env_from_metadata(env_meta=meta, render=False, render_offscreen=False, use_image_obs=False)
    return env, None


def raw_obs(env) -> dict:
    """All robosuite observations (the policy's wrapper keeps only the keys the policy was trained on): the values
    robosuite stored at the end of the last step or reset, i.e. what the policy saw. Not force_update=True: that
    re-samples the sensors and resets their timers, which changes the policy's next observation, so a setup that
    reads the sensors every step (the API setups) would no longer match "no monitor" on the same seed."""
    return env.env._get_observations(force_update=False)


def readings(o: dict, action: np.ndarray, full: bool = False) -> list[float]:
    """The 26 cheap channels in the API's order: eef_pos, gripper_qpos, joint_pos, joint_vel, the action. With
    full=True also the 7 object channels of features.build: can position, can-to-gripper offset, its distance, from
    the same object observation the recordings store (robosuite's object-state: [0:3] offset, [7:10] can position)."""
    x = [o["robot0_eef_pos"], o["robot0_gripper_qpos"], o["robot0_joint_pos"], o["robot0_joint_vel"],
         np.asarray(action, dtype=float)]
    if full:
        obj = np.asarray(o["object-state"], dtype=float)
        x += [obj[7:10], obj[0:3], [np.linalg.norm(obj[0:3])]]
    return [float(v) for v in np.concatenate(x)]


def success(env) -> bool:
    return bool(env.is_success()["task"])


def rot_error(q_target, q_now) -> np.ndarray:
    """Axis-angle rotation (world frame) taking the current orientation to the target (robosuite quats: x, y, z, w)."""
    from scipy.spatial.transform import Rotation as Rot

    return (Rot.from_quat(q_target) * Rot.from_quat(q_now).inv()).as_rotvec()


def stop_and_home(env, home: dict, grip: float) -> dict:
    """Hold still (zero motion, gripper unchanged), then drive back to the start pose with the gripper open.
    Returns the simulator steps each phase took and whether a cap was hit."""
    n_stop, prev = 0, raw_obs(env)["robot0_eef_pos"].copy()
    while n_stop < MAX_STOP_STEPS:
        env.step(np.r_[np.zeros(6), grip])
        n_stop += 1
        now = raw_obs(env)["robot0_eef_pos"].copy()
        if np.linalg.norm(now - prev) * HZ < STILL_SPEED:
            break
        prev = now
    n_home = go_home(env, home) if "q" in home else _go_home_cartesian(env, home)
    return {"stop_steps": n_stop, "home_steps": n_home, "stop_capped": n_stop >= MAX_STOP_STEPS,
            "home_capped": n_home >= MAX_HOME_STEPS}


def at_home(o: dict, home: dict) -> bool:
    return (np.linalg.norm(home["pos"] - o["robot0_eef_pos"]) < HOME_POS_TOL
            and np.linalg.norm(rot_error(home["quat"], o["robot0_eef_quat"])) < HOME_ROT_TOL)


def arm_indexes(env) -> tuple:
    r = env.env.robots[0]
    return (r, np.asarray(r._ref_arm_joint_pos_indexes), np.asarray(r._ref_arm_joint_vel_indexes),
            np.asarray(r._ref_arm_joint_actuator_indexes))


def go_home(env, home: dict) -> int:
    """Return to the start pose with a joint-space move, as an industrial arm does after an abort.

    Why not the policy's pose controller (OSC): driving the gripper straight home in Cartesian space left the arm
    stuck at the elbow's joint limit, 30 cm from home, in 3-4 of 18 test stops (seeds 9000-9005, steps 44, 90, 131;
    Nov 28). The joint move reached home in 18 of 18 (median 2.1 s, longest 3.1 s).

    How: one control step opens the gripper; then every 1/20 s the joint target moves at most HOME_DQ rad per joint
    (1 rad/s, well under the Panda's joint speed limits) towards the start angles, and a joint PD with gravity
    compensation tracks it at the simulator's own rate, clipped to the arm's torque limits. Home = within the pose
    tolerance and nearly still. Returns the control steps used (MAX_HOME_STEPS = capped)."""
    r, qa, va, ca = arm_indexes(env)
    E, sim = env.env, env.env.sim
    env.step(np.r_[np.zeros(6), -1.0])                       # open the gripper (one normal control step)
    lo, hi = r.torque_limits
    kd, n_sub = 2 * HOME_ZETA * np.sqrt(HOME_KP), int(round(1 / E.control_freq / E.model_timestep))
    q_t = sim.data.qpos[qa].copy()
    for n in range(1, MAX_HOME_STEPS):
        q_t = q_t + np.clip(home["q"] - q_t, -HOME_DQ, HOME_DQ)
        for _ in range(n_sub):
            tau = HOME_KP * (q_t - sim.data.qpos[qa]) - kd * sim.data.qvel[va] + sim.data.qfrc_bias[va]
            sim.data.ctrl[ca] = np.clip(tau, lo, hi)
            sim.step()
        sim.forward()
        # the sensors were not updated by these raw physics steps, so re-sample them (only stopped tries get here)
        if at_home(E._get_observations(force_update=True), home) and np.abs(sim.data.qvel[va]).max() < 0.1:
            return n + 1
    return MAX_HOME_STEPS


def _go_home_cartesian(env, home: dict) -> int:
    """Stand-ins without joints (the tests' point gripper): drive the gripper straight home."""
    n_home = 0
    while n_home < MAX_HOME_STEPS:
        o = raw_obs(env)
        if at_home(o, home):
            break
        dp, dr = home["pos"] - o["robot0_eef_pos"], rot_error(home["quat"], o["robot0_eef_quat"])
        env.step(np.r_[np.clip(dp / 0.05, -1, 1), np.clip(dr / 0.5, -1, 1), -1.0])
        n_home += 1
    return n_home


# ================================================================ policies
class ReplayPolicy:
    """Stand-in for the trained policy: plays a recorded Can attempt's actions from its recorded start state.
    Only for checking the loop end to end; its retries just replay the actions again."""

    def __init__(self, n: int):
        import h5py

        with h5py.File(CAN_DATA, "r") as f:
            keys = sorted(f["data"], key=lambda s: int(s.split("_")[1]))
            rng = np.random.default_rng(0)
            self.demos = [(k, f["data"][k]["states"][0], f["data"][k]["actions"][()])
                          for k in rng.choice(keys, size=n, replace=False)]
        self.i, self.t = 0, 0

    def begin_attempt(self, env, k: int) -> None:
        self.i = k % len(self.demos)
        env.reset()
        env.reset_to({"states": self.demos[self.i][1]})

    def start_episode(self):
        self.t = 0

    def __call__(self, ob):
        acts = self.demos[self.i][2]
        a = acts[min(self.t, len(acts) - 1)]
        self.t += 1
        return a


def begin(env, policy, seed: int, k: int, dist: "Disturbance"):
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    dist.before_reset(env)
    if isinstance(policy, ReplayPolicy):
        policy.begin_attempt(env, k)
        obs = env.get_observation()
    else:
        env.reset()
        # robomimic's own rollout (run_trained_agent.py) resets, then resets again to the same state: "hack that is
        # necessary for robosuite tasks". Without it our policy picked 6 of 20 on seeds 9000-9019 instead of 16 of 20
        # (Abdallah, Nov 28; 87% with robomimic's script on seeds 2000-2499).
        obs = env.reset_to(env.get_state())
    dist.after_reset(env, seed)
    return env.get_observation() if dist.active else obs


# ================================================================ disturbances (configs/disturbances.json)
class Disturbance:
    """Seeded disturbances. With the default settings every hook does nothing and touches nothing."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        p = cfg.get("push", {})
        self.active = (cfg.get("start_range_scale", 1.0) != 1.0 or cfg.get("action_noise_std", 0.0) > 0
                       or cfg.get("can_friction_scale", 1.0) != 1.0 or p.get("probability", 0.0) > 0)
        self._ranges, self._friction = None, None
        self.rng, self.push_at = np.random.default_rng(0), None

    @staticmethod
    def _can_body(env) -> int:
        return int(next(iter(env.env.obj_body_id.values())))          # PickPlaceCan: one object, the can

    def before_reset(self, env) -> None:
        sc = self.cfg.get("start_range_scale", 1.0)
        if sc == 1.0:
            return
        pi = env.env.placement_initializer
        samplers = list(getattr(pi, "samplers", {}).values()) or [pi]
        if self._ranges is None:
            self._ranges = [(list(s_.x_range), list(s_.y_range)) for s_ in samplers]
        for s_, (xr, yr) in zip(samplers, self._ranges):
            s_.x_range = [float(np.mean(xr) + sc * (v - np.mean(xr))) for v in xr]
            s_.y_range = [float(np.mean(yr) + sc * (v - np.mean(yr))) for v in yr]

    def after_reset(self, env, seed: int) -> None:
        self.rng = np.random.default_rng([seed, 6])                   # its own stream, not the policy's
        self.push_at = None
        if not self.active:
            return
        model, bid = env.env.sim.model, self._can_body(env)
        geoms = np.flatnonzero(np.asarray(model.geom_bodyid) == bid)
        fs = self.cfg.get("can_friction_scale", 1.0)
        if fs != 1.0:
            if self._friction is None:
                self._friction = np.array(model.geom_friction[geoms, 0])
            model.geom_friction[geoms, 0] = self._friction * fs     # absolute, so it never compounds
        p = self.cfg.get("push", {})
        if p.get("probability", 0.0) > 0 and self.rng.random() < p["probability"]:
            lo, hi = p["step_range"]
            ang = self.rng.uniform(0, 2 * np.pi)
            self.push_at = int(self.rng.integers(lo, hi + 1))
            self.push_force = p["newtons"] * np.array([np.cos(ang), np.sin(ang), 0.0])
            self.push_steps = int(p["duration_steps"])

    def action(self, a: np.ndarray) -> np.ndarray:
        sd = self.cfg.get("action_noise_std", 0.0)
        if sd <= 0:
            return a
        b = np.array(a, dtype=float)
        b[:6] = np.clip(b[:6] + self.rng.normal(0, sd, 6), -1, 1)
        return b

    def tick(self, env, step: int) -> None:
        """Apply or clear the push, counted in policy steps since the attempt began (across tries)."""
        if self.push_at is None:
            return
        on = self.push_at <= step < self.push_at + self.push_steps
        env.env.sim.data.xfrc_applied[self._can_body(env), :3] = self.push_force if on else 0.0


# ================================================================ one attempt under one setup
def attempt(env, policy, api: Api, setup: str, seed: int, k: int, timeout_step: int,
            dist: "Disturbance | None" = None, realtime: bool = False) -> tuple[dict, list[dict]]:
    dist = dist or Disturbance({})
    obs = begin(env, policy, seed, k, dist)
    o = raw_obs(env)
    home = {"pos": o["robot0_eef_pos"].copy(), "quat": o["robot0_eef_quat"].copy()}
    if hasattr(env.env, "robots"):                  # robosuite: also the start joint angles, for go_home
        _, qa, _, _ = arm_indexes(env)
        home["q"] = env.env.sim.data.qpos[qa].copy()
    steps_total, stops, tries, picked, person = 0, [], 0, False, False
    policy_steps, stopping_steps, tick = 0, 0, time.perf_counter()
    while True:
        tries += 1
        policy.start_episode()
        sid = api.start(setup, f"seed {seed} try {tries}") if setup in API_SETUPS else None
        alarm, t = False, 0
        while t < HORIZON:
            a = np.asarray(policy(ob=obs), dtype=float)
            if sid is not None:
                alarm = api.step(sid, readings(raw_obs(env), a, setup == "M2_rf_full"))["alarm"]
            elif setup == "timeout":
                alarm = t >= timeout_step
            if alarm:
                break
            dist.tick(env, policy_steps)
            obs, _, _, _ = env.step(dist.action(a))
            t += 1
            policy_steps += 1
            if realtime:                                # 20 steps (and API calls) per wall-clock second
                tick += 1 / HZ
                time.sleep(max(0.0, tick - time.perf_counter()))
            if success(env):
                picked = True
                break
        if sid is not None:
            api.end(sid)
        steps_total += t
        if picked or not alarm:
            break                                   # a pick, or a failure that ran to the horizon unnoticed
        s = stop_and_home(env, home, float(a[-1]))
        steps_total += s["stop_steps"] + s["home_steps"]
        stopping_steps += s["stop_steps"] + s["home_steps"]
        tick = time.perf_counter()
        s.update({"setup": setup, "seed": seed, "try": tries, "alarm_step": t})
        stops.append(s)
        if tries > MAX_RETRIES:
            person = True                           # third alarm: stopped, a person resets the cell
            break
        obs = env.get_observation()
    seconds = steps_total / HZ + (0 if picked else RESET_SECONDS)
    row = {"setup": setup, "seed": seed, "picked": picked, "tries": tries, "stops": len(stops),
           "person_called_after_stops": person, "manual_reset": not picked, "steps": steps_total, "seconds": seconds,
           "first_try_picked": picked and tries == 1, "seconds_robot_working": policy_steps / HZ,
           "seconds_stopping_and_home": stopping_steps / HZ, "seconds_manual_reset": 0 if picked else RESET_SECONDS}
    return row, stops


def timeout_step_from_dev() -> int:
    """R0: the step 95% of development successes are done by (checkpoints 7, 9, 10, 12; split dev)."""
    import csv

    with open(ROOT / "data" / "splits" / "robomimic_splits.csv", newline="") as f:
        dev = {r["demo"] for r in csv.DictReader(f) if r["split"] == "dev" and r["success"] == "1"}
    with open(ROOT / "data" / "processed" / "robomimic_attempts_clean.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    col = next(c for c in rows[0] if c in ("first_success_step", "success_step", "t_success"))
    first = [float(r[col]) for r in rows if r["demo"] in dev and r[col] not in ("", "nan")]
    return int(np.quantile(first, 0.95))


# ================================================================ main
def main():
    import csv

    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", help="trained policy checkpoint (.pth)")
    ap.add_argument("--replay", type=int, help="stand-in: replay this many recorded Can attempts (pipeline check)")
    ap.add_argument("--attempts", type=int, default=100)
    ap.add_argument("--seed", type=int, default=9000, help="first seed; attempt i uses seed + i (same for every setup). "
                    "9000 and up: pipeline checks (the default); 3003-3202: the comparison run only")
    ap.add_argument("--setups", nargs="*", default=list(SETUPS), choices=SETUPS)
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--realtime", action="store_true",
                    help="pace the loop at 20 Hz wall clock (slower; shows the API keeps up at 20 calls per second)")
    ap.add_argument("--disturbances", default=str(DISTURBANCES))
    a = ap.parse_args()
    if not (a.policy or a.replay):
        ap.error("give --policy <checkpoint> or --replay N")
    api = Api(a.api)
    print("API:", api.health()["status"])
    env, policy = make_env(a.policy)
    if a.replay:
        policy, n = ReplayPolicy(a.replay), a.replay
    else:
        n = a.attempts
    tag = a.tag or ("replay" if a.replay else f"s{a.seed}_n{n}")
    timeout_step = timeout_step_from_dev()
    dcfg_text = Path(a.disturbances).read_text(encoding="utf-8")
    dcfg = json.loads(dcfg_text)
    dist = Disturbance(dcfg)
    if not dcfg.get("frozen"):
        print("NOTE: the disturbance settings are not marked frozen (configs/disturbances.json): fine for a pipeline "
              "check, not for the reported run (Checklist task 06).")
    print(f"{n} attempts x {len(a.setups)} setups, seeds {a.seed}..{a.seed + n - 1}, timeout at step {timeout_step}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, stops, t0 = [], [], time.time()
    for k in range(n):
        for setup in a.setups:
            r, s = attempt(env, policy, api, setup, a.seed + k, k, timeout_step, dist, a.realtime)
            rows.append(r)
            stops += s
        if (k + 1) % 10 == 0 or k == n - 1:
            done = {s_: sum(r["picked"] for r in rows if r["setup"] == s_) for s_ in a.setups}
            print(f"  {k + 1}/{n} attempts, picks so far {done} ({time.time() - t0:.0f} s)", flush=True)
    for name, data in (("attempts", rows), ("stops", stops)):
        if data:
            with open(OUT / f"{name}_{tag}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    lat = np.array(api.latency) * 1000
    info = {"tag": tag, "attempts": n, "setups": a.setups, "first_seed": a.seed, "policy": a.policy or "replay",
            "timeout_step": timeout_step, "reset_seconds": RESET_SECONDS, "hz": HZ, "horizon": HORIZON,
            "max_retries": MAX_RETRIES, "api_calls": len(lat), "realtime": a.realtime,
            "disturbances": dcfg, "disturbances_sha256": hashlib.sha256(dcfg_text.encode()).hexdigest(),
            "disturbances_frozen": bool(dcfg.get("frozen")),
            "api_latency_ms": {"median": float(np.median(lat)), "p99": float(np.percentile(lat, 99)),
                               "max": float(lat.max())} if len(lat) else None,
            "minutes": round((time.time() - t0) / 60, 1)}
    (OUT / f"run_info_{tag}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
