"""Freeze the real-arm model the selection memo picked: M3_gbt_grip (GBT + the 8 E21 gripper features).

Christia's scripts/select_and_freeze.py refits M1/M2 itself and leaves a TODO for a teammate's model. This is that
model's freeze, following the same recipe (memo rules R7 and R8) so the bundle has the same format:

    R7  threshold and calibrator from leave-one-policy-out scores on ALL development data (tb.tune's validation
        folds), at every false-alarm target; calibration Platt or isotonic, whichever has the lower Brier score.
    R8  final model refitted on all development data at the headline time (5 s), saved with its threshold and
        calibrator, and fingerprinted (SHA-256) in configs/frozen_model.json.

Settings are the ones task 07 chose on validation folds (reports/task07/grip/run_info_armnetbench.json): class
balance from "chosen_balance", 30 Optuna trials with the shared seed, so the tuned parameters reproduce the ones
task 07 recorded (checked below). The lockbox is never read: only rows with split == "dev" are used.

Usage (project folder, virtual environment active), after the memo is final and before it is signed:
    python scripts/freeze_gbt_grip.py            writes models/final_armnetbench_cheap.joblib and its entry
                                                  "armnetbench/cheap" in configs/frozen_model.json
    python scripts/freeze_gbt_grip.py --force    overwrite an existing bundle (only before the signatures)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import task07_gbt as g7  # noqa: E402  (registers "gbt" in the task 02 pipeline)
from task07_gbt import tb  # noqa: E402

DATASET, TIER, NAME = "armnetbench", "cheap", "M3_gbt_grip"
BUNDLE = ROOT / "models" / f"final_{DATASET}_{TIER}.joblib"
FROZEN = ROOT / "configs" / "frozen_model.json"
RUN_INFO = ROOT / "reports" / "task07" / "grip" / f"run_info_{DATASET}.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(trials: int = 30) -> dict:
    """Refit M3_gbt_grip on all development data and save the bundle; returns its frozen_model.json entry."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from features.build import build_features

    info = json.loads(RUN_INFO.read_text(encoding="utf-8"))
    bal = info["chosen_balance"][TIER]
    meta, arrays, split, _, _, eligible, to_steps = g7.load(DATASET)
    head = tb.HEADLINE[DATASET]
    steps = to_steps[head]
    X_all, mode = tb.features(DATASET, TIER, steps, arrays, meta.id)
    if mode != "team":
        sys.exit("Refusing to freeze: the team feature module is not in place (features/build.py).")
    X_all = np.hstack([X_all, g7.gripper_features(steps, meta.id)])
    use = (split == "dev").to_numpy() & eligible[head] & np.isfinite(X_all).all(1)
    X, y, g = X_all[use], meta.y.to_numpy()[use], meta.group.to_numpy()[use]
    assert not set(np.unique(g)) & set(meta.group[(split == "lockbox").to_numpy()]), "lockbox policy in training data"

    fa = tb.PRIMARY_FA[DATASET]
    params, s_val, y_val, g_val, _ = tb.tune("gbt", X, y, g, bal, fa, trials)          # R7: all development data
    recorded = info["shap"][TIER]["params"]
    if params != recorded:
        print(f"WARNING: tuned parameters differ from task 07's record\n  now:      {params}\n  recorded: {recorded}")
    thr = {k: tb.threshold_at(s_val, y_val, f) for k, f in tb.FA_TARGETS.items()}
    method, _ = tb.choose_calibrator(s_val, y_val, g_val)
    cal = (LogisticRegression(C=1e6, max_iter=1000).fit(tb._logit(s_val)[:, None], y_val) if method == "platt"
           else IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s_val, y_val))
    final = tb.fit("gbt", params, X, y, bal)
    names = list(build_features(DATASET, TIER, steps).columns) + g7.GRIP_NAMES
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "calibration_method": method, "calibrator": cal, "thresholds": thr,
                 "operating_point": tb.primary_key(DATASET), "dataset": DATASET, "tier": TIER, "prefix_steps": steps,
                 "model_name": NAME, "params": params, "balance": bal,
                 "features": "features.build.summarise + task07_gbt.gripper_from_prefix (E21)",
                 "feature_names": names}, BUNDLE)
    return {"model_name": NAME, "owner": "Abdallah", "file": str(BUNDLE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha(BUNDLE), "params": params, "balance": bal, "calibration": method, "thresholds": thr,
            "n_training_attempts": int(use.sum()), "n_training_failures": int(y.sum()),
            "prefix_steps": steps, "frozen_by": "scripts/freeze_gbt_grip.py", "frozen_on": time.strftime("%Y-%m-%d %H:%M")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing bundle (only before the signatures)")
    ap.add_argument("--trials", type=int, default=30)
    a = ap.parse_args()
    if BUNDLE.exists() and not a.force:
        sys.exit(f"Already frozen ({BUNDLE.relative_to(ROOT)}). Use --force only before the memo is signed.")
    t0 = time.time()
    entry = freeze(a.trials)
    cfg = json.loads(FROZEN.read_text(encoding="utf-8")) if FROZEN.exists() else {"models": {}}
    cfg.setdefault("models", {})[f"{DATASET}/{TIER}"] = entry
    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    FROZEN.write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    op = tb.primary_key(DATASET)
    print(f"Frozen {NAME}: {entry['n_training_attempts']} development attempts ({entry['n_training_failures']} failures), "
          f"calibration {entry['calibration']}, threshold {entry['thresholds'][op]:.4f} ({op}), "
          f"{time.time() - t0:.0f} s\n  {entry['file']}  sha256 {entry['sha256'][:16]}...\n  entry written to {FROZEN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
