"""Data for the dashboard (task 07, Rasha). No Streamlit here, so every piece can be tested on its own.

Real arm (ArmNetBench SO-101), development attempts only until the lockbox opens (Dec 1):
    attempts()            the attempts with task, policy, outcome, length and whether their videos are downloaded
    readings(ep)          what the robot sends per step: 6 joint readings + 6 joint commands (the API's inputs)
    api_risk(ep, url)     streams those readings to the API one step at a time (20 Hz) and collects every check:
                          the deployed model's risk and alarm (serving/monitor.py: the frozen M3_gbt_grip, one check at
                          5 s, 10% false alarms)
    deployed_check(t)     the deployed model's check closest to t (the frozen model has only the one at 5 s)
    heldout(ep)           the same model's and the best rule's (R1) scores from the evaluation files, where the
                          attempt's policy was held out of training (unseen-policy folds), with their thresholds
    top_sensors(ep, t)    the features that pushed the deployed model's risk up at check t (LightGBM SHAP values,
                          the same method as task 07's SHAP tables), with plain names
    clip(ep, view)        the attempt's top or front camera video, cut from the dataset's AV1 file and re-encoded
                          to H.264 (browsers play it), cached in dashboard/clips/ (git-ignored)
    made_up()             a made-up attempt for the skeleton (no data, no API needed)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
REAL = ROOT / "data" / "raw" / "armnetbench"
CLIPS = ROOT / "dashboard" / "clips"
HZ = 20
CHECKS = [2, 4, 5, 6, 8]                       # seconds the evaluation scores; the frozen API model checks at 5 s only
ML_FILE = ROOT / "reports" / "task07" / "grip" / "armnetbench_M3_gbt_grip.csv"
RULE_FILE = ROOT / "reports" / "predictions" / "armnetbench_R1.csv"
FA_KEY = "thr_fa10"                            # the real arm's operating point: 10% false alarms
JOINTS = ["shoulder pan", "shoulder lift", "elbow flex", "wrist flex", "wrist roll", "gripper"]
STAT_WORDS = {"last": "latest value", "mean": "average", "std": "variation", "min": "lowest value",
              "max": "highest value", "change": "change since the start"}
GRIP_WORDS = {"grip_err_last1s_mean": "gripper tracking error, last second (average)",
              "grip_err_last1s_absmax": "gripper tracking error, last second (largest)",
              "grip_err_last1s_std": "gripper tracking error, last second (variation)",
              "grip_pos_speed_last1s": "gripper speed, last second",
              "grip_cmd_speed_last1s": "gripper command speed, last second",
              "grip_grasp_time": "when the gripper was told to close",
              "grip_err_after_grasp": "gripper tracking error after the close command",
              "grip_closed_after_grasp": "how far the gripper moved after the close command"}


# ================================================================ attempts and readings
@lru_cache(maxsize=1)
def episodes_meta() -> pd.DataFrame:
    f = next((REAL / "meta" / "episodes").rglob("*.parquet"))
    cols = ["episode_index", "length"] + [f"videos/observation.images.{v}/{k}" for v in ("top", "front")
                                          for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    return pd.read_parquet(f, columns=cols).set_index("episode_index")


def video_path(ep: int, view: str) -> Path:
    m = episodes_meta().loc[ep]
    c, f = int(m[f"videos/observation.images.{view}/chunk_index"]), int(m[f"videos/observation.images.{view}/file_index"])
    return REAL / "videos" / f"observation.images.{view}" / f"chunk-{c:03d}" / f"file-{f:03d}.mp4"


def clip_path(ep: int, view: str) -> Path:
    """The attempt's ready clip (a clips folder copied from a teammate needs no dataset videos)."""
    return CLIPS / f"episode_{ep}_{view}.mp4"


@lru_cache(maxsize=1)
def _attempts() -> pd.DataFrame:
    sp = pd.read_csv(ROOT / "data" / "splits" / "armnetbench_splits.csv")
    sp = sp[sp.split == "dev"][["episode_index", "policy_type", "task", "success"]]
    em = episodes_meta()
    sp = sp[sp.episode_index.isin(em.index)].copy()
    sp["seconds"] = em.loc[sp.episode_index, "length"].to_numpy() / HZ
    return sp.rename(columns={"episode_index": "episode", "policy_type": "policy"}).reset_index(drop=True)


def attempts() -> pd.DataFrame:
    """Development attempts (lockbox never listed) with what the dashboard shows about them. Whether the videos
    are downloaded is checked on every call, so files downloaded while the dashboard runs show up."""
    a = _attempts().copy()
    a["videos"] = [all(video_path(e, v).exists() or clip_path(e, v).exists() for v in ("top", "front"))
                   for e in a.episode]
    return a


@lru_cache(maxsize=1)
def _frames() -> pd.DataFrame:
    files = sorted((REAL / "data").rglob("*.parquet"))
    return pd.concat([pd.read_parquet(p, columns=["episode_index", "frame_index", "observation.state", "action"])
                      for p in files], ignore_index=True)


def readings(ep: int) -> np.ndarray:
    """Every step of the attempt: 6 joint readings then 6 joint commands (the order the API expects)."""
    fr = _frames()
    fr = fr[fr.episode_index == ep].sort_values("frame_index")
    if fr.empty:
        raise KeyError(f"episode {ep} not found")
    return np.hstack([np.stack(fr["observation.state"].to_numpy()), np.stack(fr["action"].to_numpy())]).astype(float)


# ================================================================ risk: the API (deployed model)
def _call(url: str, method: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(url.rstrip("/") + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def api_risk(ep: int, url: str = "http://127.0.0.1:8000", realtime: bool = False) -> dict:
    """Stream the attempt to the API step by step, as the robot would, until the last check (8 s) or the end.
    Returns the checks (time, risk, threshold, alarm), the first alarm and the round-trip times."""
    R = readings(ep)
    sid = _call(url, "POST", "/session", {"dataset": "armnetbench", "note": f"dashboard episode {ep}"})["session_id"]
    checks, lat, tick = [], [], time.perf_counter()
    try:
        for row in R[: max(CHECKS) * HZ]:
            t0 = time.perf_counter()
            r = _call(url, "POST", f"/session/{sid}/step", {"readings": [float(v) for v in row]})
            lat.append(time.perf_counter() - t0)
            if r["checked_now"]:
                c = r["latest_check"]
                checks.append({"t": float(c["time_s"]), "risk": float(c["risk"]), "threshold": float(c["threshold"]),
                               "alarm": bool(c["alarm"]), "probability": c.get("probability")})
            if realtime:
                tick += 1 / HZ
                time.sleep(max(0.0, tick - time.perf_counter()))
    finally:
        _call(url, "DELETE", f"/session/{sid}")
    first = next((c["t"] for c in checks if c["alarm"]), None)
    return {"checks": checks, "first_alarm": first, "steps_sent": len(lat),
            "latency_ms_median": float(np.median(lat) * 1000) if lat else None}


def api_health(url: str = "http://127.0.0.1:8000") -> dict | None:
    try:
        return _call(url, "GET", "/health")
    except Exception:
        return None


# ================================================================ risk: held-out evaluation scores
@lru_cache(maxsize=2)
def _pred(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def heldout(ep: int) -> dict:
    """The model's and the best rule's scores for this attempt when its policy was held out (the evaluation's
    unseen-policy folds), at every check the attempt was still running, with each one's 10%-false-alarm threshold."""
    out = {}
    for name, path in (("ml", ML_FILE), ("rule", RULE_FILE)):
        d = _pred(path)
        d = d[d.id == ep].sort_values("t")
        out[name] = [{"t": float(r.t), "risk": float(r.score), "threshold": float(r[FA_KEY]),
                      "alarm": bool(r.score > r[FA_KEY])} for _, r in d.iterrows()]
        out[f"{name}_first_alarm"] = next((c["t"] for c in out[name] if c["alarm"]), None)
    return out


# ================================================================ top sensors behind a check
def feature_names() -> list[str]:
    from features.build import REAL_CHEAP, STATS
    from task07_gbt import GRIP_NAMES

    return [f"{ch}__{st}" for st in STATS for ch in REAL_CHEAP] + list(GRIP_NAMES)


def plain(name: str) -> str:
    """A feature name in words, e.g. 'joint_cmd5__std' -> 'gripper command: variation'."""
    if name in GRIP_WORDS:
        return GRIP_WORDS[name]
    ch, st = name.split("__")
    kind = {"joint_pos": "reading", "joint_cmd": "command", "track_err": "tracking error"}[ch[:-1]]
    return f"{JOINTS[int(ch[-1])]} {kind}: {STAT_WORDS[st]}"


@lru_cache(maxsize=1)
def deployed():
    from serving.monitor import load_monitor

    return load_monitor("armnetbench")


def deployed_check(t: float) -> int:
    """The deployed model's check closest to t. Once frozen it has one check (5 s), so a held-out alarm at another
    time is explained by the model that is actually deployed, at its own check; the page says which time it shows."""
    return min(deployed().check_steps, key=lambda c: abs(c - t))


def top_sensors(ep: int, t: int, n: int = 5) -> pd.DataFrame:
    """The n features that raised the deployed model's risk most at check t (SHAP, log-odds units)."""
    from serving.monitor import featurize, to_channels

    m = deployed()
    R = readings(ep)[: t * HZ][None]
    if R.shape[1] < t * HZ:
        raise ValueError(f"episode {ep} ended before {t} s")
    X, ch = to_channels("armnetbench", R)
    F = featurize("armnetbench", X, ch)
    contrib = m.models[t].predict(F, pred_contrib=True)[0, :-1]
    names = feature_names()
    assert len(names) == len(contrib), "feature names do not match the model"
    df = pd.DataFrame({"feature": names, "plain": [plain(x) for x in names], "push": contrib, "value": F[0]})
    return df.sort_values("push", ascending=False).head(n).reset_index(drop=True)


# ================================================================ video clips
def ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def clip(ep: int, view: str) -> Path | None:
    """The attempt's camera video as H.264 (cut and re-encoded once, then cached). None if not downloaded."""
    out = clip_path(ep, view)
    if out.exists():
        return out
    src = video_path(ep, view)
    if not src.exists():
        return None
    m = episodes_meta().loc[ep]
    a, b = m[f"videos/observation.images.{view}/from_timestamp"], m[f"videos/observation.images.{view}/to_timestamp"]
    CLIPS.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.mp4")
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(src),
                    "-vf", "scale=512:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
                    "-an", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(out)
    return out


# ================================================================ made-up attempt (skeleton)
def made_up(seed: int = 0) -> dict:
    """A made-up failing attempt: risk rising past the threshold at 4 s, the rule alarming at 6 s."""
    rng = np.random.default_rng(seed)
    ml = [{"t": t, "risk": r, "threshold": 0.6, "alarm": r > 0.6}
          for t, r in zip(CHECKS, [0.35, 0.68, 0.74, 0.81, 0.88])]
    rule = [{"t": t, "risk": r, "threshold": 1.0, "alarm": r > 1.0}
            for t, r in zip(CHECKS, [0.2, 0.5, 0.8, 1.3, 1.6])]
    sensors = pd.DataFrame({"plain": ["gripper tracking error, last second (largest)", "gripper command: variation",
                                      "elbow flex reading: change since the start", "shoulder lift command: average",
                                      "wrist flex tracking error: highest value"],
                            "push": np.round(np.sort(rng.uniform(0.1, 0.9, 5))[::-1], 2)})
    return {"ml": ml, "rule": rule, "ml_first_alarm": 4.0, "rule_first_alarm": 6.0, "sensors": sensors,
            "seconds": 20.0, "success": False, "task": "Made-up task", "policy": "made-up policy"}
