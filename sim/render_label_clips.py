"""Task 06 (Rasha): render the 30 label-check clips, blind (no outcome or failure type on screen).

Reads reports/task06/key/label_key.csv (written by scripts/task06_label_check.py pick) and replays each attempt from
its recorded simulator states (the Can file stores the full state at every step, so the replay is exact, as in
sim/show_arm.py). Each frame shows two cameras side by side (angled: agentview; level: frontview) and only the clip
number and the time. The clip file name is the clip number, so nothing in the file reveals the attempt.

Run in the simulator environment, from the project folder:
    Windows:     .venv-sim/Scripts/python sim/render_label_clips.py
    WSL/Linux:   PYTHONPATH= MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python sim/render_label_clips.py
Output: sim/videos/label_check/clip_01.mp4 ... clip_30.mp4 (git-ignored: *.mp4)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import h5py
import imageio
import numpy as np
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/robomimic/v1.5/can/mg/low_dim_sparse_v15.hdf5"
KEY = ROOT / "reports/task06/key/label_key.csv"
OUT = ROOT / "sim/videos/label_check"
CAMERAS = ("agentview", "frontview")
H, W, FPS = 360, 480, 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", help="only these clips, e.g. clip_01 clip_02")
    a = ap.parse_args()
    with open(KEY, newline="") as f:
        rows = [r for r in csv.DictReader(f) if not a.clips or r["clip"] in a.clips]
    ObsUtils.initialize_obs_modality_mapping_from_dict({"low_dim": ["robot0_eef_pos", "robot0_eef_quat"], "rgb": []})
    env = EnvUtils.create_env_from_metadata(FileUtils.get_env_metadata_from_dataset(str(DATA)),
                                            render=False, render_offscreen=True, use_image_obs=False)
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(DATA, "r") as f:
        for r in rows:
            g = f["data"][r["demo"]]
            states = g["states"][()]
            env.reset()
            env.reset_to({"states": states[0], "model": g.attrs["model_file"]})
            path = OUT / f"{r['clip']}.mp4"
            with imageio.get_writer(path, fps=FPS) as video:
                for t, s in enumerate(states):
                    env.reset_to({"states": s})
                    views = [env.render(mode="rgb_array", height=H, width=W, camera_name=c).copy() for c in CAMERAS]
                    for v, c in zip(views, ("angled", "level")):
                        cv2.putText(v, c, (W - 85, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    frame = np.concatenate(views, axis=1)
                    cv2.putText(frame, r["clip"], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(frame, f"{t / FPS:4.1f} s", (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (255, 255, 255), 2)
                    video.append_data(frame)
            print(f"saved {path} ({len(states)} steps)", flush=True)


if __name__ == "__main__":
    main()
