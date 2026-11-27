"""Replay recorded RoboMimic Can attempts in the MuJoCo simulator and save a video.

Each attempt in the dataset stores the full simulator state at every step,
so we can put the simulator back into exactly those states and film it.
This is the same robot, can and table the dataset was recorded with.

Run inside WSL, with the sim-env environment active:
    PYTHONPATH= MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python sim/show_arm.py
    PYTHONPATH= MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python sim/show_arm.py --demos demo_3617

Output: sim/videos/<demo>.mp4 (open it from Windows).
"""
import argparse
from pathlib import Path

import cv2
import h5py
import imageio
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/robomimic/v1.5/can/mg/low_dim_sparse_v15.hdf5"
# Checkpoint 12 (the strongest robot): one success, one that never lifts the
# can, one that lifts it and then drops it (types from Christia's EDA).
DEFAULT = {"demo_3602": "success",
           "demo_3601": "failure: never lifted",
           "demo_3617": "failure: lifted then dropped"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", nargs="+", default=list(DEFAULT))
    p.add_argument("--camera", default="agentview",
                   help="agentview (front), birdview (top) or robot0_eye_in_hand")
    args = p.parse_args()

    # robomimic needs to know which observation keys exist before making the env.
    ObsUtils.initialize_obs_modality_mapping_from_dict(
        {"low_dim": ["robot0_eef_pos", "robot0_eef_quat"], "rgb": []})
    env_meta = FileUtils.get_env_metadata_from_dataset(str(DATA))
    env = EnvUtils.create_env_from_metadata(
        env_meta, render=False, render_offscreen=True, use_image_obs=False)

    out_dir = ROOT / "sim" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(DATA, "r") as f:
        for demo in args.demos:
            g = f["data"][demo]
            states = g["states"][()]
            success = bool(g["rewards"][()].max() > 0)
            label = DEFAULT.get(demo, "success" if success else "failure")

            env.reset()
            env.reset_to({"states": states[0], "model": g.attrs["model_file"]})
            path = out_dir / f"{demo}.mp4"
            with imageio.get_writer(path, fps=20) as video:
                for t, s in enumerate(states):
                    env.reset_to({"states": s})
                    frame = env.render(mode="rgb_array", height=480, width=640,
                                       camera_name=args.camera).copy()
                    color = (0, 170, 0) if success else (200, 0, 0)
                    cv2.putText(frame, f"{demo}  {label}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(frame, f"step {t}/{len(states) - 1}  ({t / 20:.1f} s)",
                                (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                    video.append_data(frame)
            print(f"saved {path}  ({len(states)} steps, {label})")


if __name__ == "__main__":
    main()
