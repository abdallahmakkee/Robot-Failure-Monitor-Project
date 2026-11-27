"""E24 (analysis plan, Christia, agreed with Abdallah): the same 8 gripper features for every model, real arm only.

E21 gave the gripper features to GBT only (M3_gbt_grip), so its lead over LR and RF mixed two changes: the model
and the features. This script fits logistic regression and random forest with exactly the same extra features,
through the unchanged task 02 pipeline, so the ladder compares like with like:
    - features: shared features (features/build.py) + gripper_features() from scripts/task07_gbt.py, unchanged
    - frozen splits, development data only, unseen-policy folds (leave one real-arm policy out)
    - nested CV: 30 Optuna trials, thresholds at 5/10/20% false alarms and the deployment bar, calibration, all
      chosen on validation folds inside the training data
    - class balance: the three options compared at 5 s on validation folds; that choice is used at 2, 4, 6, 8 s
Models: M1_logreg_grip, M2_rf_grip. Nothing else is tried (see E24 in experiments/analysis_plan.md).

Writes:
    reports/task07/grip/armnetbench_M1_logreg_grip.csv, armnetbench_M2_rf_grip.csv
        shared format, chosen balance only; next to E21's armnetbench_M3_gbt_grip.csv, outside
        reports/predictions/ until the selection memo is updated for E24
    reports/e24/all_balances_armnetbench.csv    every balance option
    reports/e24/run_info_armnetbench.json       chosen settings per fold
    reports/e24/paired_armnetbench.csv          paired bootstrap of detection at 10% false alarms
    reports/e24/RESULT.md                       the tables E24 asks for, with false-alarm rates

Usage (project folder, virtual environment active):
    python scripts/e24_gripper_ladder.py --quick     smoke test: 3 trials, 5 s only, a few minutes
    python scripts/e24_gripper_ladder.py             full run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import task02_baselines as tb  # noqa: E402  (the shared pipeline)
import task07_gbt as g7  # noqa: E402  (Abdallah's E21 gripper features; importing it only adds the "gbt" model)
from features import predictions  # noqa: E402

DATASET = "armnetbench"
GRIP_DIR = ROOT / "reports" / "task07" / "grip"
OUT = ROOT / "reports" / "e24"
NAMES = {"logreg": "M1_logreg_grip", "rf": "M2_rf_grip"}
PLAIN = {"logreg": "M1_logreg", "rf": "M2_rf"}


def best_rules(key: str) -> dict:
    """Best rule per prediction time, chosen by validation detection only (same rule as task 02 --merge)."""
    files = [f for f in tb.PRED_DIR.glob(f"{DATASET}_*.csv") if f.stem.split("_")[1][:1] in tb.RULE_PREFIXES]
    if not files:
        return {}
    r = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return {t: d.groupby("model").val_detection.mean().idxmax() for t, d in r.groupby("t")}


def load_rows(path: Path, model: str, chosen_balance: str | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    d = pd.read_csv(path)
    d = d[d.model == model]
    if chosen_balance and "balance" in d:
        d = d[d.balance == chosen_balance]
    return d


def run(trials: int, quick: bool) -> None:
    t0 = time.time()
    meta, arrays, split, tiers, times, eligible, to_steps = g7.load(DATASET)
    head = tb.HEADLINE[DATASET]
    times = [head] + ([] if quick else [s for s in times if s != head])
    dev = (split == "dev").to_numpy()
    fa, key, tier = tb.PRIMARY_FA[DATASET], tb.primary_key(DATASET), "cheap"
    print(f"E24 {DATASET}: {dev.sum()} development attempts, trials = {trials}, times = {times}")

    preds, val_by_balance = [], {}
    info = {"experiment": "E24", "dataset": DATASET, "trials": trials, "seed": tb.SEED, "gripper_features": g7.GRIP_NAMES,
            "folds": [], "chosen_balance": {}}
    for s in times:
        X_all, feat_mode = tb.features(DATASET, tier, to_steps[s], arrays, meta.id)
        assert feat_mode == "team", "shared feature module not found"
        X_all = np.hstack([X_all, g7.gripper_features(to_steps[s], meta.id)])
        use = dev & eligible[s] & np.isfinite(X_all).all(1)
        X, y, g, ids = X_all[use], meta.y.to_numpy()[use], meta.group.to_numpy()[use], meta.id.to_numpy()[use]
        for model in ["logreg", "rf"]:
            opts = tb.BALANCES if s == head else [info["chosen_balance"][model]]
            for bal in opts:
                for test_grp in np.unique(g):
                    te = g == test_grp
                    best, s_val, y_val, g_val, vscore = tb.tune(model, X[~te], y[~te], g[~te], bal, fa, trials)
                    thr = {k: tb.threshold_at(s_val, y_val, f) for k, f in tb.FA_TARGETS.items()}
                    cal_method, cal = tb.choose_calibrator(s_val, y_val, g_val)
                    sc = tb.fit(model, best, X[~te], y[~te], bal).predict_proba(X[te])[:, 1]
                    preds.append(pd.DataFrame({
                        "dataset": DATASET, "id": ids[te], "tier": tier, "t": s, "model": NAMES[model], "balance": bal,
                        "fold": str(test_grp), "y": y[te], "score": sc, "prob": cal(sc),
                        **{f"thr_{k}": v for k, v in thr.items()}}))
                    val_by_balance.setdefault((model, bal), []).append(vscore)
                    info["folds"].append({"t": s, "model": model, "balance": bal, "test_group": str(test_grp),
                                          "params": best, "calibration": cal_method,
                                          "validation_detection": vscore, "thresholds": thr})
                    print(f"  t={s:<2} {model:6s} {bal:11s} test={test_grp}: detection "
                          f"{tb.detection(sc, y[te], thr[key]):.2f} ({time.time() - t0:.0f} s)")
            if s == head:
                # chosen on validation folds only, never on test folds
                info["chosen_balance"][model] = max(tb.BALANCES, key=lambda b: np.mean(val_by_balance[(model, b)]))

    pred = pd.concat(preds, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    GRIP_DIR.mkdir(parents=True, exist_ok=True)
    pred.to_csv(OUT / f"all_balances_{DATASET}.csv", index=False)
    chosen = pred[[info["chosen_balance"][m] == b for m, b in
                   zip(pred.model.map({v: k for k, v in NAMES.items()}), pred.balance)]]
    paths = [predictions.write(d, DATASET, name, out_dir=GRIP_DIR) for name, d in chosen.groupby("model")]

    # Everything E24 compares, on the same attempts: the two new models, their plain versions (task 02's chosen
    # balance), E21's GBT + gripper, and the validation-chosen best rule at each time.
    t2 = tb.OUT / f"run_info_{DATASET}.json"
    t2_bal = json.loads(t2.read_text())["chosen_balance"] if t2.exists() else {}
    others = [load_rows(tb.PRED_DIR / f"{DATASET}_{PLAIN[m]}.csv", PLAIN[m], t2_bal.get(f"{tier}/{m}")) for m in PLAIN]
    gbt_grip = load_rows(GRIP_DIR / f"{DATASET}_M3_gbt_grip.csv", "M3_gbt_grip")
    rules = best_rules(key)
    rule_rows = []
    for t, r in rules.items():
        d = load_rows(tb.PRED_DIR / f"{DATASET}_{r}.csv", r)
        rule_rows.append(d[d.t == t] if len(d) else d)
    allp = pd.concat([chosen.drop(columns="balance"), *[o.drop(columns="balance", errors="ignore") for o in others],
                      gbt_grip.drop(columns="balance", errors="ignore"), *rule_rows], ignore_index=True)
    allp = allp[allp.t.isin(times)]

    pairs = [("M1_logreg_grip", "M1_logreg", "Q1: gain from the features"),
             ("M2_rf_grip", "M2_rf", "Q1: gain from the features"),
             ("M3_gbt_grip", "M1_logreg_grip", "Q2: gripper ladder"),
             ("M3_gbt_grip", "M2_rf_grip", "Q2: gripper ladder"),
             ("M2_rf_grip", "M1_logreg_grip", "Q2: gripper ladder")]
    rng = np.random.default_rng(tb.SEED)
    rows = []
    for t, d in allp.groupby("t"):
        cmp = pairs + [(m, rules[t], "vs best rule") for m in ("M1_logreg_grip", "M2_rf_grip", "M3_gbt_grip")
                       if t in rules]
        for a, b, q in cmp:
            r = tb.paired(d, a, b, key, rng)
            if r:
                lo = r["diff_ci_low"]
                rows.append({"t": t, "question": q, **r, "matches": lo >= -0.05})
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT / f"paired_{DATASET}.csv", index=False)

    table = tb.summarise_preds(allp, DATASET)
    cols = ["t", "model", "n_test", f"detection_{key}", "detection_ci_low", "detection_ci_high",
            "false_alarm_rate", "fa_ci_low", "fa_ci_high", "false_alarms_per_hour", "roc_auc"]
    table = table[[c for c in cols if c in table]].sort_values(["t", f"detection_{key}"], ascending=[True, False])
    table.to_csv(OUT / f"table_{DATASET}.csv", index=False)

    info["minutes"] = round((time.time() - t0) / 60, 1)
    info["best_rule_by_time"] = rules
    info["missing"] = [n for n, d in (("M3_gbt_grip", gbt_grip), *[(PLAIN[m], o) for m, o in zip(PLAIN, others)])
                       if d.empty]
    (OUT / f"run_info_{DATASET}.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    note = "**QUICK RUN (3 trials, 5 s only): pipeline check, do not report these numbers.**\n\n" if quick else ""
    missing = (f"Missing inputs (comparisons skipped): {', '.join(info['missing'])}.\n\n" if info["missing"] else "")
    (OUT / "RESULT.md").write_text(
        f"# E24: gripper features for every model (real arm, development data only)\n\n{note}{missing}"
        f"Pre-registered in experiments/analysis_plan.md (E24) before running. Same pipeline as task 02 and E21; "
        f"only LR and RF are new, with E21's 8 gripper features. Operating point: {fa:.0%} false alarms "
        f"(thresholds from validation folds only). Class balance chosen on validation folds: {info['chosen_balance']}. "
        f"Best rule per time (validation): {rules}. 'Matches' = lower 95% bound >= -5 points.\n\n"
        f"## Detection and false alarms\n\n{tb.md_table(table.round(3))}\n\n"
        f"## Paired comparisons (same attempts, detection at {key})\n\n"
        f"{tb.md_table(paired.round(3)) if len(paired) else '(none)'}\n\n"
        "Caveat (E24): the gripper features were chosen on development data (E20 failed, E21 worked), so the "
        "development gains may be optimistic; the lockbox is the honest test.\n", encoding="utf-8")
    print(f"Done in {info['minutes']} min. Predictions: {', '.join(map(str, paths))}. Result: {OUT / 'RESULT.md'}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30, help="Optuna trials per fold (same budget as every model)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 trials, 5 s only")
    a = ap.parse_args()
    run(3 if a.quick else a.trials, a.quick)
