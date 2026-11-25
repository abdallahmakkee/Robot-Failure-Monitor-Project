"""Imperfect-sensor wrapper (Task 02, Rasha): make the simulator's exact object state look like a real camera.

The simulator gives the can's pose exactly, instantly and at every step. A real camera-based tracker is noisy, late
and sometimes loses the object. This module corrupts the object state of EXISTING recorded test attempts in three
ways, and nothing else (no new attempts are created):

1. Noise: Gaussian position noise (mm, per axis) and a random small rotation (degrees, per axis) on the can pose.
2. Delay: the monitor at step t sees the camera frame captured at step t - d (d = delay_ms at 20 Hz; 100 ms = 2 steps).
   Before the first frame arrives there is no value.
3. Dropped frames: frames are lost in bursts (a two-state Markov chain with the given long-run drop rate and mean
   burst length), as when the gripper hides the can.

The can-to-gripper pose is not corrupted separately. As on a real robot, it is recomputed from the (noisy, late)
camera pose of the can and the robot's own CURRENT gripper pose, which the robot knows exactly from its joints.
It is computed exactly as robosuite 1.5.1 computes it, with the camera in place of the simulator's can sensor:
rel(t) = inverse(gripper pose at t) * (can pose REPORTED AT STEP t-1). robosuite evaluates the relative-pose sensor
before the can-pose sensor in each step, so it reads the previous step's cached can pose. We checked this on all
3,900 recorded Can attempts: the formula reproduces every recorded relative pose from step 1 on (largest difference
0.0017 mm and about 0.1 degrees), while the same-step formula is off by up to 0.3 m when the can moves. At step 0 the recorded relative pose is invalid
(no previous value) in every attempt; the wrapper returns NaN there. Copying the simulator's behaviour means a
model trained on the clean recordings sees exactly the clean recordings when all faults are zero.

Small joint-position noise for the cheap sensors is a separate function (``corrupt_joints``).

Two ways to use it, with identical results for the same attempt id and seed:
* ``corrupt_attempt``: a whole recorded attempt at once (offline tests, experiment E13).
* ``ImperfectCamera``: one step at a time (the closed loop, Task 08).

The random numbers depend only on (seed, attempt id), never on the order attempts are processed or on the setting.
So every monitor sees exactly the same corrupted attempts (paired comparison), and a sweep over one factor reuses the
same underlying draws (smoother curves).

Object-state layout of RoboMimic Can (robosuite 1.5.1 sensor order; checked on the real file by the tests):
    [0:3] can-to-gripper position, [3:7] can-to-gripper quaternion,
    [7:10] can position (world), [10:14] can quaternion (world); quaternions are (x, y, z, w).
"""
from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "imperfect_sensors.json"
_CAMERA_STREAM, _JOINT_STREAM = 0, 1
_MAX_STREAM_STEPS = 10_000


# ----------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class ObjectLayout:
    """Where each part of the object pose sits in the object-state vector."""
    rel_pos: slice = slice(0, 3)
    rel_quat: slice = slice(3, 7)
    pos: slice = slice(7, 10)
    quat: slice = slice(10, 14)
    size: int = 14


CAN_LAYOUT = ObjectLayout()


@dataclass(frozen=True)
class SensorFaults:
    """How imperfect the sensors are. All zeros (the default) reproduces the clean data exactly."""
    pos_noise_mm: float = 0.0       # std of position noise per axis
    rot_noise_deg: float = 0.0      # std of rotation noise per axis (rotation vector)
    delay_ms: float = 0.0           # camera latency
    drop_rate: float = 0.0          # long-run share of camera frames lost
    drop_burst_frames: float = 1.0  # mean length of a run of lost frames
    joint_noise_rad: float = 0.0    # std of joint-position noise (cheap sensors)
    control_hz: float = 20.0

    def __post_init__(self):
        for name in ("pos_noise_mm", "rot_noise_deg", "delay_ms", "drop_rate", "joint_noise_rad"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.control_hz <= 0:
            raise ValueError("control_hz must be > 0")
        if self.drop_burst_frames < 1:
            raise ValueError("drop_burst_frames must be >= 1")
        if not 0 <= self.drop_rate < 1:
            raise ValueError("drop_rate must be in [0, 1)")
        if self._enter_drop_prob() > 1:
            raise ValueError("drop_rate too high for this burst length: need drop_rate <= L / (L + 1)")

    @property
    def delay_steps(self) -> int:
        """Delay in control steps (rounded): 100 ms = 2, 200 ms = 4, 300 ms = 6 at 20 Hz."""
        return int(round(self.delay_ms * self.control_hz / 1000.0))

    def _enter_drop_prob(self) -> float:
        p, b = self.drop_rate, 1.0 / self.drop_burst_frames
        return p * b / (1 - p)


def load_settings(name: str = "realistic", path: Path | str = CONFIG_PATH) -> SensorFaults:
    """A named setting from the frozen config ('realistic' or 'clean')."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return SensorFaults(control_hz=cfg["control_hz"], **cfg[name])


def sweep_settings(path: Path | str = CONFIG_PATH) -> list[tuple[str, float, SensorFaults]]:
    """One-factor-at-a-time sweep: (factor, value, settings), the other factors at 'realistic'."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    base = load_settings("realistic", path)
    return [(factor, v, replace(base, **{factor: v}))
            for factor, values in cfg["sweeps"].items() for v in values]


# ------------------------------------------------------------------------- random draws
def _rng(attempt_id, seed: int, stream: int, part: int) -> np.random.Generator:
    """Generator that depends only on (seed, attempt id, stream, part)."""
    key = zlib.crc32(str(attempt_id).encode("utf-8"))
    return np.random.default_rng([int(seed), key, stream, part])


def _camera_draws(attempt_id, seed: int, n: int):
    """Standard draws for n camera frames. Separate generators per kind, so the first n rows are the same
    whatever n is (needed for batch and streaming to agree)."""
    u = _rng(attempt_id, seed, _CAMERA_STREAM, 0).random(n)
    pos = _rng(attempt_id, seed, _CAMERA_STREAM, 1).standard_normal((n, 3))
    rot = _rng(attempt_id, seed, _CAMERA_STREAM, 2).standard_normal((n, 3))
    return u, pos, rot


def _drops(u: np.ndarray, faults: SensorFaults) -> np.ndarray:
    """Lost frames from a two-state Markov chain driven by uniforms u.
    Long-run share lost = drop_rate; mean run of lost frames = drop_burst_frames."""
    lost = np.zeros(len(u), dtype=bool)
    if faults.drop_rate == 0 or len(u) == 0:
        return lost
    enter, stay = faults._enter_drop_prob(), 1.0 - 1.0 / faults.drop_burst_frames
    lost[0] = u[0] < faults.drop_rate                  # start from the long-run distribution
    for s in range(1, len(u)):
        lost[s] = u[s] < (stay if lost[s - 1] else enter)
    return lost


# ----------------------------------------------------------------------- pose helpers
def _align_sign(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Flip quaternions to the same hemisphere as ref (q and -q are the same rotation)."""
    flip = np.einsum("ij,ij->i", q, ref) < 0
    q = q.copy()
    q[flip] *= -1
    return q


def _measure(obj_rows: np.ndarray, pos_n: np.ndarray, rot_n: np.ndarray, faults: SensorFaults,
             layout: ObjectLayout):
    """What the camera reports for each captured frame: noisy world position and rotation of the can."""
    p = obj_rows[:, layout.pos] + faults.pos_noise_mm / 1000.0 * pos_n
    noise = Rotation.from_rotvec(np.deg2rad(faults.rot_noise_deg) * rot_n)
    q = (noise * Rotation.from_quat(obj_rows[:, layout.quat])).as_quat()
    return p, _align_sign(q, obj_rows[:, layout.quat])


def _relative(p_prev, q_prev, eef_pos, eef_quat, rel_quat_ref):
    """Can pose reported at the previous step, seen from the gripper at this step (robosuite 1.5.1 order)."""
    grip = Rotation.from_quat(eef_quat)
    rel_p = grip.inv().apply(p_prev - eef_pos)
    rel_q = _align_sign((grip.inv() * Rotation.from_quat(q_prev)).as_quat(), rel_quat_ref)
    return rel_p, rel_q


def _check_shapes(obj, eef_pos, eef_quat, layout):
    obj, eef_pos, eef_quat = (np.asarray(a, dtype=float) for a in (obj, eef_pos, eef_quat))
    if obj.ndim != 2 or obj.shape[1] != layout.size:
        raise ValueError(f"obj must be (T, {layout.size}), got {obj.shape}")
    if eef_pos.shape != (len(obj), 3) or eef_quat.shape != (len(obj), 4):
        raise ValueError("eef_pos must be (T, 3) and eef_quat (T, 4), with the same T as obj")
    if np.isnan(obj).any() or np.isnan(eef_pos).any() or np.isnan(eef_quat).any():
        raise ValueError("inputs must be clean (no NaN): the wrapper adds the imperfections")
    return obj, eef_pos, eef_quat


# --------------------------------------------------------------------- whole attempts
def corrupt_attempt(obj, eef_pos, eef_quat, faults: SensorFaults, attempt_id, seed: int = 490,
                    fill: str = "nan", layout: ObjectLayout = CAN_LAYOUT) -> dict:
    """Corrupt the object state of one recorded attempt.

    Args:
        obj: (T, 14) clean object state; eef_pos (T, 3), eef_quat (T, 4, xyzw): the robot's gripper pose.
        attempt_id: e.g. "demo_12"; with seed it fixes every random draw.
        fill: "nan" leaves steps with no new camera frame empty (NaN), so the monitor must fall back;
              "hold" repeats the last frame received, recomputing the relative pose with the current gripper pose.
              Steps before the first frame arrives are NaN in both modes.

    Returns a dict:
        obj          (T, 14) what the monitor sees (NaN where there is no value)
        fresh        (T,) True where a new camera frame arrived at this step
        has_value    (T,) True where the can pose [7:14] is filled
        has_relative (T,) True where the can-to-gripper pose [0:7] is filled (needs a value at the previous step,
                     so it is always False at step 0, as in the recordings)
        age_steps    (T,) steps since the shown can-pose frame was captured (NaN where empty); = delay when fresh
    """
    if fill not in ("nan", "hold"):
        raise ValueError("fill must be 'nan' or 'hold'")
    obj, eef_pos, eef_quat = _check_shapes(obj, eef_pos, eef_quat, layout)
    T, d = len(obj), faults.delay_steps
    u, pos_n, rot_n = _camera_draws(attempt_id, seed, T)
    lost = _drops(u, faults)
    p_meas, q_meas = _measure(obj, pos_n, rot_n, faults, layout)

    t = np.arange(T)
    s = t - d
    fresh = (s >= 0) & ~lost[np.clip(s, 0, None)]
    src = np.where(fresh, s, -1)
    if fill == "hold":
        src = np.maximum.accumulate(src)          # last frame received so far (frames arrive in order)
    has = src >= 0
    out = np.full((T, layout.size), np.nan)
    out[has, layout.pos] = p_meas[src[has]]
    out[has, layout.quat] = q_meas[src[has]]
    has_rel = np.r_[False, has[:-1]]                 # relative pose uses the can pose reported one step earlier
    tt = t[has_rel]
    if len(tt):
        out[tt, layout.rel_pos], out[tt, layout.rel_quat] = _relative(
            out[tt - 1, layout.pos], out[tt - 1, layout.quat], eef_pos[tt], eef_quat[tt], obj[tt, layout.rel_quat])
    age = np.where(has, t - src, np.nan).astype(float)
    return {"obj": out, "fresh": fresh, "has_value": has, "has_relative": has_rel, "age_steps": age}


def corrupt_joints(joint_pos, faults: SensorFaults, attempt_id, seed: int = 490) -> np.ndarray:
    """Add small Gaussian noise (radians) to joint positions. Uses its own random stream, so it never changes the
    camera corruption of the same attempt."""
    joint_pos = np.asarray(joint_pos, dtype=float)
    noise = _rng(attempt_id, seed, _JOINT_STREAM, 0).standard_normal(joint_pos.shape)
    return joint_pos + faults.joint_noise_rad * noise


def corrupt_many(objs, eef_pos, eef_quat, attempt_ids, faults: SensorFaults, seed: int = 490,
                 fill: str = "nan", layout: ObjectLayout = CAN_LAYOUT) -> dict:
    """corrupt_attempt over a stack of attempts: objs (N, T, 14), eef_pos (N, T, 3), eef_quat (N, T, 4)."""
    if len(attempt_ids) != len(objs) or len(set(map(str, attempt_ids))) != len(attempt_ids):
        raise ValueError("need one unique attempt id per attempt")
    parts = [corrupt_attempt(o, p, q, faults, a, seed, fill, layout)
             for o, p, q, a in zip(objs, eef_pos, eef_quat, attempt_ids)]
    return {k: np.stack([r[k] for r in parts]) for k in parts[0]}


# ------------------------------------------------------------------------- streaming
class ImperfectCamera:
    """Step-by-step version for the closed loop. Gives exactly the same output as corrupt_attempt.

    cam = ImperfectCamera(load_settings("realistic"), attempt_id="loop_seed7_try1")
    for each control step:  r = cam.step(true_obj_14, eef_pos_3, eef_quat_4)
    r is a dict with the same keys as corrupt_attempt, for this one step (obj is a (14,) vector).
    """

    def __init__(self, faults: SensorFaults, attempt_id, seed: int = 490, fill: str = "nan",
                 layout: ObjectLayout = CAN_LAYOUT, max_steps: int = _MAX_STREAM_STEPS):
        if fill not in ("nan", "hold"):
            raise ValueError("fill must be 'nan' or 'hold'")
        self.faults, self.fill, self.layout = faults, fill, layout
        self._u, self._pos_n, self._rot_n = _camera_draws(attempt_id, seed, max_steps)
        self._lost = _drops(self._u, faults)
        self._frames: list[tuple[np.ndarray, np.ndarray]] = []   # camera measurement per captured step
        self._last_src = -1
        self._prev = None            # can pose reported at the previous step, or None
        self.t = 0

    def step(self, obj_t, eef_pos_t, eef_quat_t) -> dict:
        t, L = self.t, self.layout
        if t >= len(self._u):
            raise RuntimeError("attempt longer than max_steps")
        obj_t, eef_pos_t, eef_quat_t = _check_shapes(np.reshape(obj_t, (1, -1)), np.reshape(eef_pos_t, (1, 3)),
                                                     np.reshape(eef_quat_t, (1, 4)), L)
        p, q = _measure(obj_t, self._pos_n[t:t + 1], self._rot_n[t:t + 1], self.faults, L)
        self._frames.append((p[0], q[0]))                     # captured now, delivered after the delay
        s = t - self.faults.delay_steps
        fresh = bool(s >= 0 and not self._lost[s])
        if fresh:
            src = s
            self._last_src = s
        elif self.fill == "hold":
            src = self._last_src
        else:
            src = -1
        out = np.full(L.size, np.nan)
        if src >= 0:
            out[L.pos], out[L.quat] = self._frames[src]
        has_rel = self._prev is not None
        if has_rel:
            rp, rq = _relative(self._prev[0][None], self._prev[1][None], eef_pos_t, eef_quat_t,
                               obj_t[:, L.rel_quat])
            out[L.rel_pos], out[L.rel_quat] = rp[0], rq[0]
        self._prev = (out[L.pos].copy(), out[L.quat].copy()) if src >= 0 else None
        self.t += 1
        return {"obj": out, "fresh": fresh, "has_value": src >= 0, "has_relative": has_rel,
                "age_steps": float(t - src) if src >= 0 else float("nan")}


def describe(faults: SensorFaults) -> str:
    """One-line description for plot titles and logs."""
    d = asdict(faults)
    return (f"noise {d['pos_noise_mm']:g} mm / {d['rot_noise_deg']:g} deg, delay {d['delay_ms']:g} ms "
            f"({faults.delay_steps} steps), {d['drop_rate']:.0%} frames lost (bursts of {d['drop_burst_frames']:g}), "
            f"joint noise {d['joint_noise_rad']:g} rad")
