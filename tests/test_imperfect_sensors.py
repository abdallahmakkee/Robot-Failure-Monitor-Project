"""Tests for the imperfect-sensor wrapper (evaluation/imperfect_sensors.py)."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluation.imperfect_sensors import (CAN_LAYOUT, ImperfectCamera, SensorFaults, corrupt_attempt,
                                          corrupt_joints, corrupt_many, describe, load_settings,
                                          sweep_settings)

L = CAN_LAYOUT


def make_attempt(T=150, seed=0):
    """A smooth synthetic attempt recorded the way robosuite 1.5.1 records it: the relative pose at step t is the can
    pose of step t-1 seen from the gripper at step t (built with plain matrix algebra, not the module's code);
    step 0's relative pose is junk, as in the real file."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, T)[:, None]
    can = np.array([0.1, -0.2, 0.86]) + 0.05 * np.sin(2 * np.pi * t * rng.random(3))
    eef = np.array([0.0, 0.0, 1.0]) + 0.1 * np.cos(2 * np.pi * t * rng.random(3))
    can_q = Rotation.from_rotvec(0.5 * np.sin(3 * t) * np.array([1, 0.5, 0.2])).as_quat()
    eef_q = Rotation.from_rotvec(np.array([np.pi, 0, 0]) + 0.3 * np.cos(2 * t) * np.array([0, 1, 0.3])).as_quat()
    obj = np.empty((T, 14))
    obj[0, 0:7] = [0.3, -0.1, 0.9, 1.0, 0.0, 0.0, 0.0]          # junk, like the recordings
    for i in range(T):
        obj[i, 7:10], obj[i, 10:14] = can[i], can_q[i]
        if i == 0:
            continue
        Re = Rotation.from_quat(eef_q[i]).as_matrix()
        Rc = Rotation.from_quat(can_q[i - 1]).as_matrix()
        obj[i, 0:3] = Re.T @ (can[i - 1] - eef[i])
        obj[i, 3:7] = Rotation.from_matrix(Re.T @ Rc).as_quat()
    return obj, eef, eef_q


def same_rotation(q1, q2, atol=1e-9):
    return np.allclose(np.abs(np.einsum("ij,ij->i", q1, q2)), 1, atol=atol)


# ------------------------------------------------------------------------------ settings
def test_config_settings():
    real, clean = load_settings("realistic"), load_settings("clean")
    assert real.delay_steps == 4 and real.drop_rate == 0.15 and real.pos_noise_mm == 10
    assert 100 <= real.delay_ms <= 300                       # plan: 100-300 ms delay
    assert clean == SensorFaults()
    sweep = sweep_settings()
    assert len(sweep) == 20
    for factor, value, s in sweep:
        assert getattr(s, factor) == value
    assert {SensorFaults(delay_ms=v).delay_steps for v in (100, 200, 300)} == {2, 4, 6}


def test_invalid_settings():
    for kw in ({"pos_noise_mm": -1}, {"drop_rate": 1.0}, {"drop_burst_frames": 0.5},
               {"drop_rate": 0.6, "drop_burst_frames": 1}, {"control_hz": 0}):
        with pytest.raises(ValueError):
            SensorFaults(**kw)
    assert "200 ms (4 steps)" in describe(load_settings())


def test_bad_inputs():
    obj, eef, eq = make_attempt(20)
    with pytest.raises(ValueError):
        corrupt_attempt(obj[:, :13], eef, eq, SensorFaults(), "a")
    with pytest.raises(ValueError):
        corrupt_attempt(obj, eef[:-1], eq, SensorFaults(), "a")
    bad = obj.copy()
    bad[3, 8] = np.nan
    with pytest.raises(ValueError):
        corrupt_attempt(bad, eef, eq, SensorFaults(), "a")
    with pytest.raises(ValueError):
        corrupt_attempt(obj, eef, eq, SensorFaults(), "a", fill="zero")


# ------------------------------------------------------------------------------ clean
def test_clean_reproduces_input():
    obj, eef, eq = make_attempt()
    r = corrupt_attempt(obj, eef, eq, SensorFaults(), "demo_1")
    assert r["has_value"].all() and r["fresh"].all() and (r["age_steps"] == 0).all()
    assert not r["has_relative"][0] and r["has_relative"][1:].all()
    assert np.isnan(r["obj"][0, :7]).all()                           # step 0 relative pose is invalid
    np.testing.assert_allclose(r["obj"][:, L.pos], obj[:, L.pos], atol=1e-12)
    np.testing.assert_allclose(r["obj"][:, L.quat], obj[:, L.quat], atol=1e-9)
    np.testing.assert_allclose(r["obj"][1:, L.rel_pos], obj[1:, L.rel_pos], atol=1e-9)
    np.testing.assert_allclose(r["obj"][1:, L.rel_quat], obj[1:, L.rel_quat], atol=1e-9)


# ------------------------------------------------------------------------------ delay
def test_delay_shifts_and_uses_current_gripper():
    obj, eef, eq = make_attempt()
    f = SensorFaults(delay_ms=200)
    r = corrupt_attempt(obj, eef, eq, f, "demo_2")
    d = f.delay_steps
    assert np.isnan(r["obj"][:d]).all() and not r["has_value"][:d].any()
    np.testing.assert_allclose(r["obj"][d:, L.pos], obj[:-d, L.pos], atol=1e-12)
    assert (r["age_steps"][d:] == d).all()
    assert not r["has_relative"][:d + 1].any() and r["has_relative"][d + 1:].all()
    # relative pose = can pose reported one step earlier (captured d + 1 steps ago), seen from the CURRENT gripper
    for t in (d + 1, 50, 149):
        Re = Rotation.from_quat(eq[t]).as_matrix()
        np.testing.assert_allclose(r["obj"][t, L.rel_pos], Re.T @ (obj[t - d - 1, L.pos] - eef[t]), atol=1e-9)


# ------------------------------------------------------------------------------ drops
def test_drop_rate_and_burst_length():
    T = 200_000
    obj = np.tile(make_attempt(2)[0][:1], (T, 1))
    eef, eq = np.tile([0.0, 0.0, 1.0], (T, 1)), np.tile([0.0, 0.0, 0.0, 1.0], (T, 1))
    f = SensorFaults(drop_rate=0.15, drop_burst_frames=3)
    lost = ~corrupt_attempt(obj, eef, eq, f, "long")["fresh"]
    assert lost.mean() == pytest.approx(0.15, abs=0.01)
    starts = np.flatnonzero(np.diff(np.r_[0, lost.astype(int)]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[lost.astype(int), 0]) == -1)
    assert (ends - starts + 1).mean() == pytest.approx(3, rel=0.05)


def test_nan_and_hold_modes():
    obj, eef, eq = make_attempt()
    f = SensorFaults(delay_ms=100, drop_rate=0.3, drop_burst_frames=3)
    rn = corrupt_attempt(obj, eef, eq, f, "demo_3", fill="nan")
    rh = corrupt_attempt(obj, eef, eq, f, "demo_3", fill="hold")
    assert (rn["fresh"] == rh["fresh"]).all()
    assert (~rn["fresh"] & rn["has_value"]).sum() == 0               # nan mode: only fresh frames
    assert np.isnan(rn["obj"][~rn["fresh"], 7:]).all()
    np.testing.assert_array_equal(rn["has_relative"][1:], rn["has_value"][:-1])
    assert np.isnan(rn["obj"][~rn["has_relative"], :7]).all()
    assert not np.isnan(rn["obj"][rn["has_relative"], :7]).any()
    first = np.flatnonzero(rh["fresh"])[0]
    assert rh["has_value"][first:].all() and not rh["has_value"][:first].any()
    for t in np.flatnonzero(~rh["fresh"] & rh["has_value"]):         # held value = last fresh frame
        last = np.flatnonzero(rh["fresh"][:t])[-1]
        np.testing.assert_allclose(rh["obj"][t, L.pos], rh["obj"][last, L.pos])
        assert rh["age_steps"][t] == rh["age_steps"][last] + (t - last)


# ------------------------------------------------------------------------------ noise
def test_noise_size():
    T = 50_000
    obj = np.tile(make_attempt(2)[0][:1], (T, 1))
    eef, eq = np.tile([0.0, 0.0, 1.0], (T, 1)), np.tile([0.0, 0.0, 0.0, 1.0], (T, 1))
    r = corrupt_attempt(obj, eef, eq, SensorFaults(pos_noise_mm=10, rot_noise_deg=5), "noise")
    err = r["obj"][:, L.pos] - obj[:, L.pos]
    np.testing.assert_allclose(err.std(axis=0), 0.010, rtol=0.03)
    np.testing.assert_allclose(err.mean(axis=0), 0, atol=3e-4)
    rv = (Rotation.from_quat(r["obj"][:, L.quat]) * Rotation.from_quat(obj[:, L.quat]).inv()).as_rotvec()
    np.testing.assert_allclose(np.rad2deg(rv).std(axis=0), 5, rtol=0.03)


# ------------------------------------------------------------------------------ no leakage
@pytest.mark.parametrize("fill", ["nan", "hold"])
def test_no_future_steps_used(fill):
    obj, eef, eq = make_attempt()
    f = load_settings("realistic")
    a = corrupt_attempt(obj, eef, eq, f, "demo_4", fill=fill)
    obj2, eef2, eq2 = obj.copy(), eef.copy(), eq.copy()
    t0 = 80
    obj2[t0 + 1:] += 0.3
    eef2[t0 + 1:] -= 0.2
    eq2[t0 + 1:] = Rotation.from_rotvec([0.3, 0.2, 0.1]).as_quat()
    b = corrupt_attempt(obj2, eef2, eq2, f, "demo_4", fill=fill)
    np.testing.assert_array_equal(a["obj"][:t0 + 1], b["obj"][:t0 + 1])
    np.testing.assert_array_equal(a["fresh"], b["fresh"])


# ------------------------------------------------------------------------------ reproducibility
def test_reproducible_and_paired():
    obj, eef, eq = make_attempt()
    f = load_settings("realistic")
    a = corrupt_attempt(obj, eef, eq, f, "demo_5")
    b = corrupt_attempt(obj, eef, eq, f, "demo_5")
    c = corrupt_attempt(obj, eef, eq, f, "demo_6")
    np.testing.assert_array_equal(a["obj"], b["obj"])
    assert not np.array_equal(np.nan_to_num(a["obj"]), np.nan_to_num(c["obj"]))
    # order of attempts does not matter
    objs = np.stack([obj, make_attempt(seed=1)[0]])
    eefs = np.stack([eef, make_attempt(seed=1)[1]])
    eqs = np.stack([eq, make_attempt(seed=1)[2]])
    m1 = corrupt_many(objs, eefs, eqs, ["x", "y"], f)
    m2 = corrupt_many(objs[::-1], eefs[::-1], eqs[::-1], ["y", "x"], f)
    np.testing.assert_array_equal(m1["obj"], m2["obj"][::-1])
    with pytest.raises(ValueError):
        corrupt_many(objs, eefs, eqs, ["x", "x"], f)


def test_common_random_numbers_across_levels():
    """Doubling the noise doubles the same error: a sweep reuses the same draws."""
    obj, eef, eq = make_attempt()
    e5 = corrupt_attempt(obj, eef, eq, SensorFaults(pos_noise_mm=5), "d")["obj"][:, L.pos] - obj[:, L.pos]
    e10 = corrupt_attempt(obj, eef, eq, SensorFaults(pos_noise_mm=10), "d")["obj"][:, L.pos] - obj[:, L.pos]
    np.testing.assert_allclose(e10, 2 * e5, atol=1e-12)


# ------------------------------------------------------------------------------ streaming
@pytest.mark.parametrize("fill", ["nan", "hold"])
def test_streaming_matches_batch(fill):
    obj, eef, eq = make_attempt()
    f = load_settings("realistic")
    batch = corrupt_attempt(obj, eef, eq, f, "loop_1", fill=fill)
    cam = ImperfectCamera(f, "loop_1", fill=fill)
    for t in range(len(obj)):
        r = cam.step(obj[t], eef[t], eq[t])
        for k in ("fresh", "has_value", "has_relative"):
            assert r[k] == batch[k][t], (k, t)
        np.testing.assert_allclose(r["obj"], batch["obj"][t], atol=1e-12, equal_nan=True)
        np.testing.assert_equal(r["age_steps"], batch["age_steps"][t])


# ------------------------------------------------------------------------------ joints
def test_joint_noise_separate_stream():
    jp = np.zeros((20_000, 7))
    noisy = corrupt_joints(jp, SensorFaults(joint_noise_rad=0.005), "demo_7")
    assert noisy.std() == pytest.approx(0.005, rel=0.03)
    np.testing.assert_array_equal(corrupt_joints(jp, SensorFaults(), "demo_7"), jp)
    obj, eef, eq = make_attempt()
    a = corrupt_attempt(obj, eef, eq, load_settings(), "demo_7")["obj"]
    b = corrupt_attempt(obj, eef, eq, replace_joint(load_settings(), 0.01), "demo_7")["obj"]
    np.testing.assert_array_equal(a, b)


def replace_joint(f, v):
    from dataclasses import replace
    return replace(f, joint_noise_rad=v)


# ------------------------------------------------------------------------------ real data
CAN_FILE = Path(__file__).resolve().parents[1] / "data" / "raw" / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5"


@pytest.mark.skipif(not CAN_FILE.exists(), reason="Can MG file not downloaded (python scripts/download_data.py)")
def test_layout_and_relative_pose_match_real_can_data():
    """With clean settings the wrapper must rebuild the recorded object state from the can pose and the gripper
    pose alone, from step 1 on. This checks the layout ([0:7] relative, [7:14] world), the relative-pose formula and
    robosuite's one-step lag on real data. (Checked on all 3,900 attempts on 25 Nov 2026; 39 here to stay fast.)"""
    h5py = pytest.importorskip("h5py")
    with h5py.File(CAN_FILE, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        for name in demos[::100]:                            # 39 attempts spread over all 13 checkpoints
            o = f["data"][name]["obs"]
            obj, eef, eq = o["object"][()], o["robot0_eef_pos"][()], o["robot0_eef_quat"][()]
            r = corrupt_attempt(obj, eef, eq, SensorFaults(), name)
            np.testing.assert_allclose(r["obj"][:, L.pos], obj[:, L.pos], atol=1e-12)
            np.testing.assert_allclose(r["obj"][:, L.quat], obj[:, L.quat], atol=1e-9)
            np.testing.assert_allclose(r["obj"][1:, L.rel_pos], obj[1:, L.rel_pos], atol=1e-5)   # 0.01 mm
            assert same_rotation(r["obj"][1:, L.rel_quat], obj[1:, L.rel_quat], atol=1e-6)
            assert np.isnan(r["obj"][0, :7]).all()
