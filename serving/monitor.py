"""The failure monitor used by the API (task 05): raw sensor readings in, failure risk and alarm out.

Features are made by the same code as the experiments (features.build.summarise, plus the E21 gripper features on
the real arm), so the API scores an attempt exactly as the evaluation did.

    real arm  (armnetbench): GBT + gripper features (M3_gbt_grip), checked at 2, 4, 5, 6, 8 s
    simulator (robomimic):   GBT, cheap sensors (M3_gbt), checked at steps 15, 30, 45, 60 (0.75 to 3 s)

Both are placeholders until the selection memo picks the final model per dataset; swapping one in only changes
`fit_monitor`. Models are trained on DEVELOPMENT data only (the lockbox is never read) with the hyperparameters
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

    def score(self, readings: np.ndarray, label) -> float:
        """Risk score (higher = more likely to fail) from the first CHECKS[label] steps of one attempt."""
        steps = CHECKS[self.dataset][label]
        R = np.asarray(readings, dtype=float)[None, :steps, :]
        X, ch = to_channels(self.dataset, R)
        return float(self.models[label].predict_proba(featurize(self.dataset, X, ch))[0, 1])

    def check(self, readings: np.ndarray, label) -> dict:
        s = self.score(readings, label)
        return {"check": label, "unit": TIME_UNIT[self.dataset], "time_s": CHECKS[self.dataset][label] / HZ,
                "risk": s, "threshold": self.thresholds[label], "alarm": bool(s > self.thresholds[label])}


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


def load_monitor(dataset: str) -> Monitor:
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
