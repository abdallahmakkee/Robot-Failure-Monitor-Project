"""Film one stop-and-retry attempt in the simulator: the monitor sees a failure coming, stops the robot early, the
retry succeeds. Demo video only: no experiment, nothing trained or tuned here.

Which monitor: the GBT monitor re-fitted on 1,000 attempts of our own policy in the E3 extra
(experiments/results/closed_loop/monitors.joblib, check at 2.25 s, threshold at 5% false alarms; reports/closed_loop/
RESULT.md: "added after the plan", 60% of failures caught at 2.25 s). Not the frozen dataset-trained monitors: those
never alarmed on our policy in the main closed-loop run (reports/closed_loop/why_no_alarm.md). The video says so.
The loop is sim/stop_and_retry.py's own code: same policy, stop, joint-space return home, retry from the scene as is.

Three steps (the simulator environment has no scikit-learn/LightGBM, the project environment has no simulator):
  1. WSL, sim-env:   python sim/record_loop_video.py dump 9000 9199
     first try of each seed, no monitor: the 45 readings the monitor would see, and what the try did by 6.5 s
     -> experiments/results/closed_loop/video_candidates.npz
  2. project venv:   python sim/record_loop_video.py score
     the re-fitted monitor's risk at 2.25 s for every candidate; lists seeds where it alarms and the try failed visibly
  3. WSL, sim-env:   python sim/record_loop_video.py film <seed> <risk>
     the attempt with the stop at 2.25 s and the retry -> reports/figures/sim_stop_and_retry.mp4
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stop_and_retry as SR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "models/policy/bc_rnn_can_ph_epoch350.pth"
CAND = ROOT / "experiments/results/closed_loop/video_candidates.npz"
MONITORS = ROOT / "experiments/results/closed_loop/monitors.joblib"
OUT = ROOT / "reports/figures/sim_stop_and_retry.mp4"
CHECK, LOOK = 45, 131          # monitor check (2.25 s); how far the unmonitored try is followed (6.55 s)
W, H = 640, 480
LIFT = 0.03                    # m above its start height: the can counts as lifted


def can_z(env) -> float:
    return float(env.env.sim.data.body_xpos[SR.Disturbance._can_body(env)][2])


def make():
    import robomimic.utils.file_utils as FileUtils

    policy, ckpt = FileUtils.policy_from_checkpoint(ckpt_path=str(POLICY), device="cpu", verbose=False)
    env, _ = FileUtils.env_from_checkpoint(ckpt_dict=ckpt, render=False, render_offscreen=True, verbose=False)
    return env, policy


def start(env, policy, seed):
    obs = SR.begin(env, policy, seed, 0, SR.Disturbance({}))
    o = SR.raw_obs(env)
    home = {"pos": o["robot0_eef_pos"].copy(), "quat": o["robot0_eef_quat"].copy()}
    _, qa, _, _ = SR.arm_indexes(env)
    home["q"] = env.env.sim.data.qpos[qa].copy()
    return obs, home


def dump(first: int, last: int) -> None:
    env, policy = make()
    seeds, R, outcome = [], [], []
    for seed in range(first, last + 1):
        obs, _ = start(env, policy, seed)
        policy.start_episode()
        z0 = zmax = can_z(env)
        rows, picked = [], False
        for t in range(LOOK):
            a = np.asarray(policy(ob=obs), dtype=float)
            if t < CHECK:
                rows.append(SR.readings(SR.raw_obs(env), a))
            obs, _, _, _ = env.step(a)
            zmax = max(zmax, can_z(env))
            if SR.success(env):
                picked = True
                break
        if len(rows) < CHECK:
            continue                              # done before the check: nothing to monitor
        state = "picked" if picked else ("missed" if zmax - z0 < LIFT else
                                         ("dropped" if can_z(env) - z0 < LIFT else "holding"))
        seeds.append(seed); R.append(rows); outcome.append(state)
        print(seed, state, flush=True)
    CAND.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CAND, seeds=np.array(seeds), R=np.array(R), outcome=np.array(outcome))
    print(f"wrote {CAND.relative_to(ROOT)}: {len(seeds)} candidates")


def score() -> None:
    import joblib

    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from features.build import CAN_CHEAP
    from serving.monitor import featurize

    m = joblib.load(MONITORS)["ml"]["2.25 s"]
    d = np.load(CAND)
    risk = m["model"].predict_proba(featurize("robomimic", d["R"], list(CAN_CHEAP)))[:, 1]
    print(f"threshold {m['threshold']:.3f} (5% false alarms on the training successes)")
    for s, o, r in zip(d["seeds"], d["outcome"], risk):
        flag = "ALARM" if r > m["threshold"] else "-"
        good = flag == "ALARM" and o in ("missed", "dropped")
        print(f"{s}  try alone: {o:<8} risk {r:.3f} {flag:<5} {'<- candidate' if good else ''}")


class Film:
    def __init__(self, env):
        self.env, self.frames, self.label, self.color, self.t = env, [], "", (255, 255, 255), 0.0

    def shot(self, n: int = 1):
        import cv2

        for _ in range(n):
            self.t += 1 / SR.HZ
            img = np.ascontiguousarray(self.env.render(mode="rgb_array", height=H, width=W, camera_name="agentview"))
            bar = np.full((70, W, 3), 40, dtype=np.uint8)
            cv2.putText(bar, self.label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, self.color, 2, cv2.LINE_AA)
            cv2.putText(bar, f"t = {self.t:4.1f} s   (simulated, 20 steps per second)", (12, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            self.frames.append(np.vstack([bar, img]))


def film(seed: int, risk: float) -> None:
    import imageio

    env, policy = make()
    obs, home = start(env, policy, seed)
    f = Film(env)
    real_at_home = SR.at_home

    def at_home_filmed(o_, h_):                  # go_home checks this once per control step: film it there
        f.shot()
        return real_at_home(o_, h_)

    log = []
    SR.at_home = at_home_filmed
    try:
        for tries in (1, 2, 3):
            policy.start_episode()
            f.label, f.color = f"Try {tries}: robot picking the can (monitor watching)", (255, 255, 255)
            picked = False
            for t in range(SR.HORIZON):
                a = np.asarray(policy(ob=obs), dtype=float)
                if tries == 1 and t == CHECK:
                    break
                obs, _, _, _ = env.step(a)
                f.shot()
                if SR.success(env):
                    picked = True
                    break
            if picked:
                f.label, f.color = f"Try {tries}: can placed - SUCCESS", (120, 255, 120)
                for _ in range(30):
                    env.step(np.r_[np.zeros(6), a[-1]])
                    f.shot()
                log.append(f"try {tries}: picked at step {t}")
                break
            if tries > 1:
                log.append(f"try {tries}: no pick within the horizon")
                break
            f.label, f.color = f"Try 1 at 2.25 s: monitor risk {risk:.2f} - ALARM: STOP, go home", (255, 90, 90)
            f.shot(12)
            SR.stop_and_home(env, home, float(a[-1]))
            f.label, f.color = "Back home: retry", (255, 220, 120)
            f.shot(6)
            log.append(f"try 1: stopped by the monitor at step {CHECK}")
            obs = env.get_observation()
    finally:
        SR.at_home = real_at_home
    OUT.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(OUT, f.frames, fps=SR.HZ, quality=8, macro_block_size=1)
    print(f"seed {seed}: " + "; ".join(log))
    print(f"wrote {OUT.relative_to(ROOT)}: {len(f.frames)} frames, {len(f.frames) / SR.HZ:.1f} s")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "dump":
        dump(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "score":
        score()
    elif cmd == "film":
        film(int(sys.argv[2]), float(sys.argv[3]))
