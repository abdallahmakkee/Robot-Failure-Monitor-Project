"""The failure monitor used by the API (task 05): raw sensor readings in, failure risk and alarm out.

Features are made by the same code as the experiments (features.build.summarise, plus the E21 gripper features on
the real arm), so the API scores an attempt exactly as the evaluation did.

    real arm  (armnetbench): GBT + gripper features (M3_gbt_grip), checked at 2, 4, 5, 6, 8 s
    simulator (robomimic):   GBT, cheap sensors (M3_gbt), checked at steps 15, 30, 45, 60 (0.75 to 3 s)

Frozen model first: when configs/frozen_model.json holds the memo's frozen model for a dataset (real arm:
M3_gbt_grip, written by scripts/freeze_gbt_grip.py), the API serves that file, checked against its SHA-256, at its
one check time (5 s), and also returns its calibrated probability. Otherwise it serves the placeholder below. Models are trained on DEVELOPMENT data only (the lockbox is never read) with the hyperparameters
and class balance tuned in task 07 (reports/task07/.../run_info_*.json). The alarm threshold for each check time
is set at the target false-alarm rate (real arm 10%, simulator 5%) on leave-one-policy-out scores of the
development successes, so it reflects a robot the model has not seen.

Build the models once (about 1 minute), then the API loads them:
    python serving/monitor.py            writes serving/artifacts/<dataset>.joblib (git-ignored)
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from features.build import CAN_CHEAP, REAL_CHEAP, load_prefix, summarise  # noqa: E402

ARTIFACTS = ROOT / "serving" / "artifacts"
FROZEN = ROOT / "configs" / "frozen_model.json"          # the selection memo's frozen models (task 04, R8)
HZ = 20
# check time label -> number of steps that must have arrived
CHECKS = {"armnetbench": {2: 40, 4: 80, 5: 100, 6: 120, 8: 160},
          "robomimic": {15: 15, 30: 30, 45: 45, 60: 60}}
TIME_UNIT = {"armnetbench": "seconds", "robomimic": "steps"}
# what the caller sends at every step, in this order
INPUTS = {"armnetbench": [f"joint_pos{i}" for i in range(6)] + [f"joint_cmd{i}" for i in range(6)],
          "robomimic": list(CAN_CHEAP)}
TARGET_FA = {"armnetbench": 0.10, "robomimic": 0.05}
MODEL_NAME = {"armnetbench": "M3_gbt_grip", "robomimic": "M3_gbt"}
RUN_INFO = {"armnetbench": ROOT / "reports/task07/grip/run_info_armnetbench.json",
            "robomimic": ROOT / "reports/task07/run_info_robomimic.json"}


def to_channels(dataset: str, R: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Caller's readings (n x T x inputs) -> the feature module's channels (real arm adds tracking error)."""
    if dataset == "armnetbench":
        return np.concatenate([R, R[:, :, 6:12] - R[:, :, 0:6]], axis=2), list(REAL_CHEAP)
    return R, list(CAN_CHEAP)


def featurize(dataset: str, X: np.ndarray, channels: list[str]) -> np.ndarray:
    """Same features as the experiments: shared summaries, plus the E21 gripper features on the real arm."""
    F = summarise(X, channels).to_numpy(dtype=float)
    if dataset == "armnetbench":
        from task07_gbt import gripper_from_prefix
        F = np.hstack([F, gripper_from_prefix(X, channels)])
    return F


@dataclass
class Monitor:
    dataset: str
    models: dict                      # check label -> fitted classifier
    thresholds: dict                  # check label -> alarm if score > threshold
    info: dict = field(default_factory=dict)
    checks: dict | None = None        # check label -> steps; None = all of CHECKS[dataset]
    calibrator: object = None         # frozen model only: raw score -> calibrated failure probability

    @property
    def check_steps(self) -> dict:
        return self.checks if self.checks is not None else CHECKS[self.dataset]

    def score(self, readings: np.ndarray, label) -> float:
        """Risk score (higher = more likely to fail) from the first check_steps[label] steps of one attempt."""
        steps = self.check_steps[label]
        R = np.asarray(readings, dtype=float)[None, :steps, :]
        X, ch = to_channels(self.dataset, R)
        return float(self.models[label].predict_proba(featurize(self.dataset, X, ch))[0, 1])

    def check(self, readings: np.ndarray, label) -> dict:
        s = self.score(readings, label)
        out = {"check": label, "unit": TIME_UNIT[self.dataset], "time_s": self.check_steps[label] / HZ,
               "risk": s, "threshold": self.thresholds[label], "alarm": bool(s > self.thresholds[label])}
        if self.calibrator is not None:
            out["probability"] = calibrated(self.calibrator, s)
        return out


def calibrated(cal, s: float) -> float:
    """Calibrated failure probability from the frozen bundle's calibrator (Platt on the logit, or isotonic)."""
    from sklearn.linear_model import LogisticRegression

    if isinstance(cal, LogisticRegression):
        z = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
        return float(cal.predict_proba([[z]])[0, 1])
    return float(np.clip(cal.predict([s])[0], 0, 1))


def _dev_attempts(dataset: str) -> pd.DataFrame:
    if dataset == "armnetbench":
        meta = pd.read_csv(ROOT / "data/processed/armnetbench_episodes_clean.csv").rename(
            columns={"episode_index": "id", "policy_type": "group"})
        split = pd.read_csv(ROOT / "data/splits/armnetbench_splits.csv").rename(columns={"episode_index": "id"})
    else:
        meta = pd.read_csv(ROOT / "data/processed/robomimic_attempts_clean.csv").rename(
            columns={"demo": "id", "checkpoint": "group"})
        split = pd.read_csv(ROOT / "data/splits/robomimic_splits.csv").rename(columns={"demo": "id"})
    meta = meta.merge(split[["id", "split"]], on="id")
    return meta[meta.split == "dev"].set_index("id")


def fit_monitor(dataset: str) -> Monitor:
    import task07_gbt  # noqa: F401  (registers the "gbt" model in the task 02 pipeline)
    import task02_baselines as tb

    tuned = json.loads(RUN_INFO[dataset].read_text())["shap"]["cheap"]
    params, balance = tuned["params"], tuned["balance"]
    dev = _dev_attempts(dataset)
    models, thresholds = {}, {}
    for label, steps in CHECKS[dataset].items():
        ids, R, ch = load_prefix(dataset, "cheap", steps)          # attempts that ended before T are dropped
        keep = pd.Index(ids).isin(dev.index)
        if dataset == "robomimic":                                  # already succeeded before T: dropped
            keep &= dev.reindex(ids)[f"done_by_step_{label}"].fillna(1).to_numpy() == 0
        X, ids = R[keep], np.asarray(ids)[keep]
        F = featurize(dataset, X, ch)
        y = 1 - dev.loc[ids, "success"].to_numpy()
        g = dev.loc[ids, "group"].astype(str).to_numpy()
        oof = np.full(len(y), np.nan)                               # scores on a policy the model has not seen
        for grp in np.unique(g):
            oof[g == grp] = tb.fit("gbt", params, F[g != grp], y[g != grp], balance).predict_proba(F[g == grp])[:, 1]
        thresholds[label] = float(np.quantile(oof[y == 0], 1 - TARGET_FA[dataset]))
        models[label] = tb.fit("gbt", params, F, y, balance)
    return Monitor(dataset, models, thresholds,
                   {"model": MODEL_NAME[dataset], "params": params, "balance": balance,
                    "target_false_alarm_rate": TARGET_FA[dataset], "trained_on": "development data only"})


def load_frozen(dataset: str) -> Monitor | None:
    """The selection memo's frozen model (configs/frozen_model.json, cheap tier) if it is there, else None.

    Only an entry whose model the API can score is used (MODEL_NAME[dataset]); its file must match the recorded
    SHA-256, so the API cannot silently serve a model other than the one frozen and signed. The frozen model was
    fitted at one time (the headline), so it is the only check.
    """
    import hashlib

    if not FROZEN.exists():
        return None
    entry = json.loads(FROZEN.read_text(encoding="utf-8")).get("models", {}).get(f"{dataset}/cheap", {})
    if entry.get("model_name") != MODEL_NAME[dataset] or "file" not in entry:
        return None
    path = ROOT / entry["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"{path} does not match the SHA-256 in {FROZEN.name}: refusing to serve it")
    b = joblib.load(path)
    label = next(k for k, v in CHECKS[dataset].items() if v == b["prefix_steps"])
    return Monitor(dataset, {label: b["model"]}, {label: b["thresholds"][b["operating_point"]]},
                   {"model": b["model_name"], "frozen": True, "file": entry["file"], "sha256": entry["sha256"],
                    "operating_point": b["operating_point"], "params": b["params"], "balance": b["balance"],
                    "calibration": b["calibration_method"], "trained_on": "development data only"},
                   checks={label: b["prefix_steps"]}, calibrator=b["calibrator"])


def load_monitor(dataset: str) -> Monitor:
    """Frozen model if configs/frozen_model.json has one for this dataset, else the task 05 placeholder."""
    frozen = load_frozen(dataset)
    if frozen is not None:
        return frozen
    path = ARTIFACTS / f"{dataset}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python serving/monitor.py  first")
    return joblib.load(path)


if __name__ == "__main__":
    import serving.monitor as sm      # pickle the class as serving.monitor.Monitor, not __main__.Monitor

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for ds in CHECKS:
        m = sm.fit_monitor(ds)
        joblib.dump(m, ARTIFACTS / f"{ds}.joblib")
        print(ds, m.info["model"], {k: round(v, 3) for k, v in m.thresholds.items()})
