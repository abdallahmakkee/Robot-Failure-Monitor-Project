"""Extra monitors the API can serve for the stop-and-retry loop (task 05, Rasha). Frozen: nothing here is fitted
on new simulator data (analysis plan, E3 second dated note of Nov 27).

    frozen_model   the memo's frozen simulator model (models/final_robomimic_<tier>.joblib: M1_logreg cheap,
                   M2_rf full), its own 5% threshold, checked at step 45 (2.25 s) only
    rule_R11       the best simulator cheap rule (task 03, memo recommendation): command jitter. Its setting and
                   direction are chosen on development data by leave-one-checkpoint-out (the same detection
                   criterion as task 03), its 5% threshold is set on those left-out scores of the development
                   successes, and it is then fitted on all development data. Checked at step 45 only.

Both have the API monitor's interface (check(readings, label) -> dict; info; checks), so the API's session/step
endpoints serve them unchanged. Build once (about 10 s), then the API loads them:
    python serving/loop_monitors.py      writes serving/artifacts/robomimic_<name>.joblib (git-ignored)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from features.build import CAN_CHEAP, CAN_FULL, summarise  # noqa: E402

ARTIFACTS = ROOT / "serving" / "artifacts"
HZ, STEP, FA = 20, 45, 0.05
NAMES = ("frozen_model", "rule_R11")


@dataclass
class FrozenModelMonitor:
    bundle: dict
    dataset: str = "robomimic"
    info: dict = field(default_factory=dict)

    @property
    def checks(self) -> dict:
        return {self.bundle["prefix_steps"]: self.bundle["prefix_steps"]}

    def check(self, readings: np.ndarray, label) -> dict:
        steps = self.bundle["prefix_steps"]
        ch = list(CAN_CHEAP if self.bundle["tier"] == "cheap" else CAN_FULL)
        R = np.asarray(readings, dtype=float)[None, :steps, :len(ch)]
        s = float(self.bundle["model"].predict_proba(summarise(R, ch).to_numpy(dtype=float))[0, 1])
        thr = self.bundle["thresholds"][self.bundle["operating_point"]]
        return {"check": label, "unit": "steps", "time_s": steps / HZ, "risk": s, "threshold": thr,
                "alarm": bool(s > thr)}


@dataclass
class RuleMonitor:
    state: dict
    threshold: float
    dataset: str = "robomimic"
    info: dict = field(default_factory=dict)
    checks: dict = field(default_factory=lambda: {STEP: STEP})

    def check(self, readings: np.ndarray, label) -> dict:
        from models.rules import RULES, Prefix

        R = np.asarray(readings, dtype=float)[None, :STEP, :len(CAN_CHEAP)]
        P = Prefix("robomimic", "cheap", STEP, HZ, np.array([0]), R, list(CAN_CHEAP), np.array(["Can"]))
        s = float(RULES["R11"].score(self.state, P, np.array([0]))[0])
        return {"check": label, "unit": "steps", "time_s": STEP / HZ, "risk": s, "threshold": self.threshold,
                "alarm": bool(s > self.threshold)}


def build_rule() -> RuleMonitor:
    """R11 at step 45: setting by leave-one-checkpoint-out on development data, threshold from those scores."""
    from models.rules import RULES, threshold_at
    from task03_rules import dev_prefix

    rule = RULES["R11"]
    P, y, folds = dev_prefix("robomimic", "cheap", STEP)
    g = folds["fold_unseen"].astype(str).to_numpy()
    best = None
    for params in rule.grid_for("robomimic"):
        oof = np.full(len(y), np.nan)
        for k in np.unique(g):
            tr, te = np.flatnonzero(g != k), np.flatnonzero(g == k)
            oof[te] = rule.score(rule.fit(P, tr, y[tr], params, False), P, te)
        thr = threshold_at(oof[y == 0], FA)
        det = float((oof[y == 1] > thr).mean())
        if best is None or det > best[0] + 1e-12:
            best = (det, params, thr)
    det, params, thr = best
    state = rule.fit(P, np.arange(len(y)), y, params, False)
    return RuleMonitor(state, thr, info={"model": "R11", "params": params, "validation_detection": det,
                                         "target_false_alarm_rate": FA, "trained_on": "development data only",
                                         **rule.describe(state)})


def build_frozen(tier: str = "cheap") -> FrozenModelMonitor:
    b = joblib.load(ROOT / "models" / f"final_robomimic_{tier}.joblib")
    return FrozenModelMonitor(b, info={"model": f"{b['model_name']} ({tier}, frozen)", "tier": tier,
                                       "threshold_key": b["operating_point"], "trained_on": "development data only"})


def load(name: str):
    path = ARTIFACTS / f"robomimic_{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python serving/loop_monitors.py  first")
    return joblib.load(path)


if __name__ == "__main__":
    import serving.loop_monitors as lm      # pickle the classes under their module name, not __main__

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for name, m in (("frozen_model", lm.build_frozen("cheap")), ("rule_R11", lm.build_rule())):
        joblib.dump(m, ARTIFACTS / f"robomimic_{name}.joblib")
        print(name, m.info)
