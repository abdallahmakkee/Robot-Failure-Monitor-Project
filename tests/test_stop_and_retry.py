"""Tests for the stop-and-retry loop (task 05) on a tiny fake simulator, through the real API code (FastAPI test
client), so they run without robosuite, MuJoCo or the trained policy."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
pytest.importorskip("httpx")
pytest.importorskip("torch")

import stop_and_retry as L  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import serving.api as api_mod  # noqa: E402

HOME = np.array([0.0, 0.0, 1.0])


class FakeEnv:
    """A point 'gripper' moved by the first three action numbers (5 cm per unit per step). The pick succeeds when
    it reaches the can. On odd seeds the policy's first try heads the wrong way (a failure in the making)."""

    def __init__(self):
        self.env = self

    def reset(self):
        self.pos = HOME + np.random.normal(0, 0.005, 3)
        self.can = HOME + np.r_[0.0, 0.3, -0.2] + np.random.normal(0, 0.01, 3)
        self.bad = bool(np.random.randint(0, 2))
        return self.get_observation()

    def get_state(self):                            # robomimic's rollout resets, then resets to the same state
        return {"pos": self.pos.copy(), "can": self.can.copy(), "bad": self.bad}

    def reset_to(self, state):
        self.pos, self.can, self.bad = state["pos"].copy(), state["can"].copy(), state["bad"]
        self.restored = True
        return self.get_observation()

    def get_observation(self):
        return {"pos": self.pos.copy(), "can": self.can.copy()}

    def _get_observations(self, force_update=True):
        return {"robot0_eef_pos": self.pos.copy(), "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.array([0.02, -0.02]), "robot0_joint_pos": np.zeros(7),
                "robot0_joint_vel": np.zeros(7),
                "object-state": np.r_[self.can - self.pos, 0, 0, 0, 1.0, self.can, 0, 0, 0, 1.0]}

    def step(self, a):
        self.pos = self.pos + np.clip(np.asarray(a[:3]), -1, 1) * 0.05
        return self.get_observation(), 0.0, False, {}

    def is_success(self):
        return {"task": bool(np.linalg.norm(self.pos - self.can) < 0.03)}


class FakePolicy:
    def __init__(self, env):
        self.env, self.tries = env, 0

    def start_episode(self):
        self.tries += 1

    def __call__(self, ob):
        if self.env.bad and self.tries == 1:
            return np.r_[0.4, 0.0, 0.0, 0, 0, 0, 1.0]                # drifts away along x
        d = (ob["can"] - ob["pos"]) / 0.05
        return np.r_[np.clip(d, -0.3, 0.3), 0, 0, 0, 1.0]


class DriftMonitor:
    """Alarms at step 45 when the gripper has drifted more than 50 cm along x."""
    check_steps = {45: 45}
    info = {"model": "drift (test)"}
    inputs = api_mod.INPUTS["robomimic"] + [f"object{i}" for i in range(7)]      # M2_rf_full: 33 readings per step

    def check(self, readings, label):
        r = float(readings[44][0] - readings[0][0])
        return {"check": label, "unit": "steps", "time_s": 2.25, "risk": r, "threshold": 0.5, "alarm": r > 0.5}


class AlwaysMonitor(DriftMonitor):
    inputs = api_mod.INPUTS["robomimic"]             # rule_R11: the 26 cheap ones

    def check(self, readings, label):
        return {"check": label, "unit": "steps", "time_s": 2.25, "risk": 1.0, "threshold": 0.0, "alarm": True}


class ApiViaTestClient(L.Api):
    def __init__(self):
        super().__init__("http://test")
        self.client = TestClient(api_mod.app)

    def _call(self, method, path, body=None):
        r = self.client.request(method, path, json=body)
        assert r.status_code == 200, r.text
        return r.json()


@pytest.fixture()
def setup(monkeypatch):
    monkeypatch.setitem(api_mod.LOOP_MONITORS, "M2_rf_full", DriftMonitor())
    monkeypatch.setitem(api_mod.LOOP_MONITORS, "rule_R11", AlwaysMonitor())
    env = FakeEnv()
    return env, FakePolicy(env), ApiViaTestClient()


def run(setup_, name, seed, timeout_step=150):
    env, pol, api = setup_
    pol.tries = 0
    return L.attempt(env, pol, api, name, seed, 0, timeout_step)


def good_and_bad_seeds():
    np.random.seed(0)
    out = {}
    for s in range(20):
        np.random.seed(s)
        env = FakeEnv()
        env.reset()
        out.setdefault(env.bad, s)
    return out[False], out[True]


def test_readings_are_the_26_cheap_channels_in_api_order():
    env = FakeEnv()
    np.random.seed(0)
    env.reset()
    r = L.readings(env._get_observations(), np.arange(7.0))
    assert len(r) == len(api_mod.INPUTS["robomimic"]) == 26
    assert r[:3] == list(env.pos) and r[-7:] == list(np.arange(7.0))


def test_full_readings_add_the_can_in_the_feature_modules_order():
    from features.build import CAN_FULL
    env = FakeEnv()
    np.random.seed(0)
    env.reset()
    o = env._get_observations()
    r = L.readings(o, np.arange(7.0), full=True)
    assert len(r) == len(CAN_FULL) == 33 and r[:26] == L.readings(o, np.arange(7.0))
    assert CAN_FULL[26:] == ["can_pos0", "can_pos1", "can_pos2", "can_to_eef0", "can_to_eef1", "can_to_eef2",
                             "can_to_eef_dist"]
    assert np.allclose(r[26:29], env.can) and np.allclose(r[29:32], env.can - env.pos)
    assert r[32] == pytest.approx(np.linalg.norm(env.can - env.pos))


def test_api_refuses_cheap_readings_for_the_full_sensor_monitor(setup):
    _, _, api = setup
    sid = api.start("M2_rf_full", "test")
    r = api.client.post(f"/session/{sid}/step", json={"readings": [0.0] * 26})
    assert r.status_code == 422 and "33 readings" in r.text
    api.end(sid)


def test_no_monitor_lets_a_failure_run_to_the_horizon_and_pays_a_reset(setup):
    good, bad = good_and_bad_seeds()
    row, stops = run(setup, "none", bad)
    assert not row["picked"] and row["tries"] == 1 and stops == []
    assert row["seconds"] == pytest.approx(L.HORIZON / L.HZ + L.RESET_SECONDS)
    row, _ = run(setup, "none", good)
    assert row["picked"] and row["tries"] == 1 and row["seconds"] < 10


def test_alarm_stops_returns_home_and_the_retry_picks(setup):
    good, bad = good_and_bad_seeds()
    row, stops = run(setup, "M2_rf_full", bad)
    assert row["picked"] and row["tries"] == 2 and len(stops) == 1
    s = stops[0]
    assert s["alarm_step"] == 44                     # alarm arrives with the 45th reading, before that step moves
    assert s["stop_steps"] >= 1 and 0 < s["home_steps"] < L.MAX_HOME_STEPS and not s["home_capped"]
    assert row["steps"] >= 44 + s["stop_steps"] + s["home_steps"]
    assert not row["manual_reset"]
    row, stops = run(setup, "M2_rf_full", good)
    assert row["picked"] and row["tries"] == 1 and stops == []


def test_home_means_back_at_the_start_pose(setup):
    env, pol, api = setup
    np.random.seed(1)
    env.reset()
    home = {"pos": env.pos.copy(), "quat": np.array([0.0, 0.0, 0.0, 1.0])}
    env.pos = env.pos + np.r_[0.6, -0.2, 0.1]
    s = L.stop_and_home(env, home, 1.0)
    assert np.linalg.norm(env.pos - home["pos"]) < L.HOME_POS_TOL and not s["home_capped"]


def test_at_most_two_retries_then_a_person_is_called(setup):
    env, _, api = setup

    class Stuck(FakePolicy):                         # every try drifts away: alarm, stop, home, again
        def __call__(self, ob):
            return np.r_[0.4, 0.0, 0.0, 0, 0, 0, 1.0]

    row, stops = L.attempt(env, Stuck(env), api, "M2_rf_full", 3, 0, 150)
    assert row["tries"] == L.MAX_RETRIES + 1 == len(stops) == row["stops"]
    assert row["person_called_after_stops"] and row["manual_reset"] and not row["picked"]
    assert row["seconds"] > L.RESET_SECONDS


def test_timeout_stops_at_its_step(setup):
    _, bad = good_and_bad_seeds()
    row, stops = run(setup, "timeout", bad, timeout_step=60)
    assert stops[0]["alarm_step"] == 60 and row["picked"] and row["tries"] == 2


def test_same_seed_same_outcome_and_sessions_are_closed(setup):
    _, bad = good_and_bad_seeds()
    a, _ = run(setup, "M2_rf_full", bad)
    b, _ = run(setup, "M2_rf_full", bad)
    assert a == b
    assert not api_mod.SESSIONS                      # every API session was ended


def test_timeout_step_comes_from_development_successes():
    t = L.timeout_step_from_dev()
    assert 44 <= t <= 150


def test_api_rejects_loop_monitors_for_the_real_arm():
    c = TestClient(api_mod.app)
    r = c.post("/session", json={"dataset": "armnetbench", "monitor": "rule_R11"})
    assert r.status_code == 422


# ------------------------------------------------------------------ disturbances and the offline estimate
def test_default_disturbances_change_nothing():
    cfg = __import__("json").loads((ROOT / "configs" / "disturbances.json").read_text(encoding="utf-8"))
    d = L.Disturbance(cfg)
    assert not d.active
    a = np.r_[0.1, -0.2, 0.3, 0, 0, 0, 1.0]
    d.after_reset(FakeEnv(), 5)                      # touches no simulator internals when inactive
    np.testing.assert_array_equal(d.action(a), a)


def test_action_noise_is_seeded_bounded_and_spares_the_gripper():
    d = L.Disturbance({"action_noise_std": 0.3})
    a = np.r_[0.9, -0.9, 0, 0, 0, 0, -1.0]

    class NoSim:                                     # noise needs no simulator access
        pass

    d.active = False                                 # skip friction/push setup (no simulator here)
    d.after_reset(NoSim(), 7)
    x = [d.action(a) for _ in range(5)]
    d.after_reset(NoSim(), 7)
    y = [d.action(a) for _ in range(5)]
    np.testing.assert_array_equal(x, y)              # same seed, same disturbances in every setup
    assert all(v[6] == -1.0 and np.all(np.abs(v[:6]) <= 1) for v in x)
    assert not np.allclose(x[0][:6], a[:6])


def test_offline_estimate_formula():
    O = pytest.importorskip("offline_estimate")
    first = np.array([40, 60, -1, -1])
    picks, secs = O.estimate(np.array([0, 0, 0, 0]), np.full(4, -1), np.array([40, 60, 50, 50]), 2.0)
    assert picks == 1 and secs == pytest.approx((41 + 61 + 51 + 51) / 4 / L.HZ)
    picks, secs = O.estimate(np.full(4, 2), np.full(4, 45), first, 2.0)          # every try stopped
    assert picks == 0 and secs == pytest.approx((45 / L.HZ + 2.0) * 3 + L.RESET_SECONDS)
    picks, secs = O.estimate(np.array([1, 1, 1, 1]), np.full(4, -1), first, 2.0)  # every failure unnoticed
    assert picks == 0 and secs == pytest.approx(L.HORIZON / L.HZ + L.RESET_SECONDS)


def test_every_attempt_resets_to_its_own_state_as_robomimic_does():
    """Without the second reset our policy picked 6 of 20 instead of 16 of 20 (tuning seeds)."""
    env = FakeEnv()
    env.restored = False
    L.begin(env, FakePolicy(env), 7, 0, L.Disturbance({}))
    assert env.restored


def test_summary_joins_parts_of_one_run_only(tmp_path, monkeypatch):
    import json

    import stop_and_retry_summary as S

    monkeypatch.setattr(S, "RUNS", tmp_path)

    def part(tag, first, n=2, **over):
        rows = ["setup,seed,picked"] + [f"{s},{first + k},True" for s in ("none", "timeout") for k in range(n)]
        (tmp_path / f"attempts_{tag}.csv").write_text("\n".join(rows) + "\n")
        info = {"first_seed": first, "attempts": n, "policy": "a/p.pth", "setups": ["none", "timeout"], "minutes": 1.0,
                "api_calls": 10, "api_latency_ms": {"median": float(first), "p99": 2.0, "max": 3.0}, **over}
        (tmp_path / f"run_info_{tag}.json").write_text(json.dumps(info))

    part("a", 3003)
    part("b", 3005, policy="/other/machine/p.pth")
    att, st, info = S.load_parts(["b", "a"])                       # any order
    assert len(att) == 8 and st.empty and info["first_seed"] == 3003 and info["attempts"] == 4
    assert info["parts"] == ["a", "b"] and info["api_calls"] == 20 and info["api_latency_ms"]["median"] == 3005
    part("overlap", 3004)
    part("gap", 3006)
    part("policy", 3005, policy="q.pth")
    part("settings", 3005, timeout_step=99)
    for bad in ("overlap", "gap", "policy", "settings"):
        with pytest.raises(SystemExit):
            S.load_parts(["a", bad])


def test_the_default_seed_is_a_tuning_seed():
    """Forgetting --seed must never touch the comparison seeds (3003-3202), as a guide example once did."""
    text = (ROOT / "sim" / "stop_and_retry.py").read_text(encoding="utf-8")
    assert '"--seed", type=int, default=9000' in text
