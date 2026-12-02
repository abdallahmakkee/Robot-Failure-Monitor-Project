"""Film one stop-and-retry attempt in the simulator (demo video only; no experiment, nothing trained or tuned).

It runs the same loop code as sim/stop_and_retry.py (our BC-RNN policy, the same stop, the same joint-space return
home, the same retry from the scene as it is) for the `timeout` setup, and saves the front camera with a caption.
Why the timeout and not our monitors: in the main closed-loop run (reports/closed_loop/stop_and_retry_s3003_n200.md)
neither the rule R11 nor the random forest M2_rf alarmed on our policy (they were trained on other robots,
reports/closed_loop/why_no_alarm.md); every stop there came from the timeout. The video says so.

Run inside WSL, simulator environment, from the project folder:
    source ~/sim-env/bin/activate
    export PYTHONPATH= MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
    python sim/record_loop_video.py --find 3003 3202        # list seeds whose first try fails and a retry picks
    python sim/record_loop_video.py --seed <seed>           # film that attempt
Output: reports/figures/sim_stop_and_retry.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stop_and_retry as SR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "models/policy/bc_rnn_can_ph_epoch350.pth"
OUT = ROOT / "reports/figures/sim_stop_and_retry.mp4"
W, H = 640, 480


class Film:
    def __init__(self, env, on: bool):
        self.env, self.on, self.frames, self.label, self.color = env, on, [], "", (255, 255, 255)
        self.t = 0.0

    def shot(self):
        self.t += 1 / SR.HZ
        if not self.on:
            return
        import cv2

        img = self.env.render(mode="rgb_array", height=H, width=W, camera_name="agentview")
        img = np.ascontiguousarray(img)
        bar = np.zeros((70, W, 3), dtype=np.uint8)
        bar[:] = (40, 40, 40)
        cv2.putText(bar, self.label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.color, 2, cv2.LINE_AA)
        cv2.putText(bar, f"t = {self.t:4.1f} s   (simulated, 20 steps per second)", (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        self.frames.append(np.vstack([bar, img]))


def run(env, policy, seed: int, timeout_step: int, film: Film) -> list[str]:
    """One attempt, timeout setup: the logic of SR.attempt, with a camera. Returns what happened in each try."""
    obs = SR.begin(env, policy, seed, 0, SR.Disturbance({}))
    o = SR.raw_obs(env)
    home = {"pos": o["robot0_eef_pos"].copy(), "quat": o["robot0_eef_quat"].copy()}
    _, qa, _, _ = SR.arm_indexes(env)
    home["q"] = env.env.sim.data.qpos[qa].copy()
    log, tries = [], 0
    real_at_home = SR.at_home

    def at_home_filmed(o_, h_):                      # go_home checks this once per control step: film it there
        film.shot()
        return real_at_home(o_, h_)

    SR.at_home = at_home_filmed
    try:
        while True:
            tries += 1
            policy.start_episode()
            film.label, film.color = f"Try {tries}: robot picking the can", (255, 255, 255)
            t, picked, alarm = 0, False, False
            while t < SR.HORIZON:
                a = np.asarray(policy(ob=obs), dtype=float)
                if t >= timeout_step:
                    alarm = True
                    break
                obs, _, _, _ = env.step(a)
                t += 1
                film.shot()
                if SR.success(env):
                    picked = True
                    break
            if picked:
                film.label, film.color = f"Try {tries}: can placed - success", (120, 255, 120)
                for _ in range(30):
                    env.step(np.r_[np.zeros(6), a[-1]])
                    film.shot()
                log.append(f"try {tries}: picked at step {t}")
                break
            if not alarm:
                log.append(f"try {tries}: ran to the horizon, no pick")
                break
            film.label, film.color = f"Try {tries}: timeout, not done by {timeout_step / SR.HZ:.1f} s - STOP, go home", \
                (255, 90, 90)
            log.append(f"try {tries}: stopped at step {t}")
            for _ in range(10):
                film.shot()
            SR.stop_and_home(env, home, float(a[-1]))
            if tries > SR.MAX_RETRIES:
                log.append("third stop: a person would reset the cell")
                break
            obs = env.get_observation()
    finally:
        SR.at_home = real_at_home
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--find", nargs=2, type=int, metavar=("FIRST", "LAST"))
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    import robomimic.utils.file_utils as FileUtils

    policy, ckpt = FileUtils.policy_from_checkpoint(ckpt_path=str(POLICY), device="cpu", verbose=False)
    env, _ = FileUtils.env_from_checkpoint(ckpt_dict=ckpt, render=False, render_offscreen=a.seed is not None,
                                           verbose=False)
    timeout_step = SR.timeout_step_from_dev()
    if a.find:
        for seed in range(a.find[0], a.find[1] + 1):
            log = run(env, policy, seed, timeout_step, Film(env, False))
            if len(log) >= 2 and "picked" in log[-1]:
                print(seed, "|", "; ".join(log), flush=True)
        return
    film = Film(env, True)
    log = run(env, policy, a.seed, timeout_step, film)
    import imageio

    OUT.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(OUT, film.frames, fps=SR.HZ, quality=8, macro_block_size=1)
    print(f"seed {a.seed}: " + "; ".join(log))
    print(f"wrote {OUT.relative_to(ROOT)}: {len(film.frames)} frames, {len(film.frames) / SR.HZ:.1f} s")


if __name__ == "__main__":
    main()
