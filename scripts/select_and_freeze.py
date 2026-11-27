"""Task 04 (Christia): selection memo and freeze.

The selection rules below are written down on Nov 25, before any real result exists, and are applied by
code, so the final choice cannot be bent towards a favourite. They use development (training-side)
results only; the lockbox is never read.

SELECTION RULES (pre-registered)
    R1  Candidates: every ML model and every rule with a prediction file in reports/predictions/ (shared format),
        at the headline operating point: real arm 5 s at 10% false alarms; simulator 2.25 s at 5% false alarms.
        Scores come from the unseen-policy development folds only.
    R2  Best ML model = highest detection at the operating point.
    R3  Simplest adequate model: walk the ML ladder from simplest to most complex
            M1_logreg < M2_rf < M3_gbt < M4_oneclass < M5_seq
        and choose the first model that "matches" the best one (paired bootstrap, lower 95% bound of its
        detection minus the best's >= -5 points). Why: the course rewards justified complexity; a more complex
        model must earn its place (analysis plan E10).
        Dated note (Nov 27, E24, written before E24 ran): on the real arm the candidates also include the gripper
        models from E21 and E24 (reports/task07/grip/), and the ladder becomes
            M1_logreg < M2_rf < M3_gbt < M4_oneclass < M5_seq < M1_logreg_grip < M2_rf_grip < M3_gbt_grip
        Why last: the 8 gripper features were designed after looking at development results, so adding them is
        the larger and less tested step. Each decision also reports the chosen model's and the best rule's
        false-alarm rate with its interval; if the chosen model's interval lies above the target, the memo says so.
    R4  Best rule = rule with the highest validation-fold detection (val_detection column), never test results.
    R5  ML vs rules: if the chosen model does not beat the best rule (paired bootstrap, lower bound > 0), the
        recommendation is to deploy the best rule (decision table, analysis plan E12), and the memo says so first.
    R6  Simulator sensors: the cheap / adaptive / full choice comes from task 03's E12 decision table; the
        adaptive budget is the one chosen on validation folds.
    R7  Threshold: re-derived for the final model from leave-one-group-out scores on all development data,
        at the operating point. Calibration (Platt or isotonic) chosen the same way.
    R8  Freeze: the final model is refitted on all development data, saved with its threshold and calibrator,
        and every input is fingerprinted (SHA-256): split files, config, prediction files, model bundle, and
        the git commit. After all three sign the memo, nothing changes before the lockbox (Dec 1).

Usage (project folder, virtual environment active):
    python scripts/select_and_freeze.py                 writes reports/selection_memo.md (no files frozen)
    python scripts/select_and_freeze.py --freeze        also refits and saves the chosen M1/M2 model:
                                                        models/final_<dataset>.joblib and configs/frozen_model.json
    If the chosen model is M3-M5 (a teammate's), --freeze records its owner and leaves a TODO: the owner adds
    the model file, and the checksum is filled in by rerunning with --freeze.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task02_baselines as T  # noqa: E402

ROOT = T.ROOT
MEMO = ROOT / "reports" / "selection_memo.md"
FROZEN = ROOT / "configs" / "frozen_model.json"
MODELS = ROOT / "models"
GRIP_DIR = ROOT / "reports" / "task07" / "grip"        # E21 and E24: gripper models, real arm only
LADDER = ["M1_logreg", "M2_rf", "M3_gbt", "M4_oneclass", "M5_seq", "M1_logreg_grip", "M2_rf_grip", "M3_gbt_grip"]
OWNER = {"M1_logreg": "Christia", "M2_rf": "Christia", "M3_gbt": "Abdallah", "M4_oneclass": "Rasha", "M5_seq": "Rasha",
         "M1_logreg_grip": "Christia (E24)", "M2_rf_grip": "Christia (E24)", "M3_gbt_grip": "Abdallah (E21)"}
MARGIN = 0.05


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + (" (uncommitted changes present)" if dirty else "")
    except FileNotFoundError:
        return "git not found"


def candidate_files() -> list[Path]:
    """reports/predictions/ plus the real-arm gripper models of E21 and E24 (dated note under R3)."""
    grip = [f for f in sorted(GRIP_DIR.glob("armnetbench_M*_grip.csv")) if f.stem.split("_", 1)[1] in LADDER]
    return sorted(T.PRED_DIR.glob("*.csv")) + grip


def load_predictions() -> pd.DataFrame:
    files = candidate_files()
    if not files:
        sys.exit("No prediction files in reports/predictions/. Run task 02 first.")
    p = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # keep only the class-balance option chosen on validation for M1/M2 (task 02 run_info)
    if "balance" in p:
        keep = p.balance.isna() | ~p.model.isin(["M1_logreg", "M2_rf"])
        for ds in p.dataset.unique():
            f = T.OUT / f"run_info_{ds}.json"
            if f.exists():
                for k, b in json.loads(f.read_text(encoding="utf-8"))["chosen_balance"].items():
                    tier, m = k.split("/")
                    keep |= (p.dataset == ds) & (p.tier == tier) & (p.model == T.MODEL_NAMES[m]) & (p.balance == b)
        p = p[keep]
    return p


def is_rule(m: str) -> bool:
    return m.startswith(T.RULE_PREFIXES)


def select(pred: pd.DataFrame, dataset: str, tier: str) -> dict:
    head = T.HEADLINE[dataset]
    key = T.primary_key(dataset)
    d = pred[(pred.dataset == dataset) & (pred.tier == tier) & (pred.t == head)]
    rng = np.random.default_rng(T.SEED)
    out = {"dataset": dataset, "tier": tier, "t": head, "operating_point": key}
    if d.empty:
        return {**out, "error": "no predictions at the headline time"}
    det = {m: float((g.score > g[f"thr_{key}"])[g.y == 1].mean()) for m, g in d.groupby("model")}
    ml = [m for m in LADDER if m in det]
    rules = [m for m in det if is_rule(m)]
    out["detection"] = det
    if not ml:
        return {**out, "error": "no ML model predictions"}
    best = max(ml, key=det.get)
    chosen, checks = best, []
    for m in ml:                                   # R3: simplest model that matches the best
        if m == best:
            chosen = m
            break
        r = T.paired(d, m, best, key, rng)
        checks.append(r)
        if r and r["diff_ci_low"] >= -MARGIN:
            chosen = m
            break
    out.update({"best_ml": best, "chosen": chosen, "ladder_checks": checks})
    fa_rng = np.random.default_rng(T.SEED + 1)        # own stream, so the paired intervals stay as before
    out["false_alarms"] = {"target": T.PRIMARY_FA[dataset], chosen: fa_rate(d, chosen, key, fa_rng)}
    if rules:                                      # R4: best rule by validation detection only
        if "val_detection" in d and d[d.model.isin(rules)].val_detection.notna().any():
            best_rule = d[d.model.isin(rules)].groupby("model").val_detection.mean().idxmax()
            out["best_rule_chosen_by"] = "validation"
        else:
            best_rule = None
            out["best_rule_chosen_by"] = "MISSING: rule files need val_detection (R4); no rule comparison made"
        if best_rule:
            r = T.paired(d, chosen, best_rule, key, rng)
            out.update({"best_rule": best_rule, "vs_best_rule": r, "ml_beats_rule": bool(r and r["diff_ci_low"] > 0)})
            out["false_alarms"][best_rule] = fa_rate(d, best_rule, key, fa_rng)
    return out


def fa_rate(d: pd.DataFrame, model: str, key: str, rng) -> tuple[float, float, float]:
    """Realized false-alarm rate on the development test folds at the operating point, with a bootstrap interval."""
    g = d[(d.model == model) & (d.y == 0)]
    alarm = (g.score > g[f"thr_{key}"]).to_numpy(dtype=float)
    if not len(alarm):
        return (float("nan"),) * 3
    lo, hi = T.boot_ci(lambda i: alarm[i].mean(), len(alarm), rng)
    return float(alarm.mean()), float(lo), float(hi)


def stub_status() -> list[str]:
    notes = []
    for f in [*T.OUT.glob("run_info_*.json"), *(ROOT / "reports" / "task03").glob("run_info_*.json")]:
        info = json.loads(f.read_text(encoding="utf-8"))
        if "stub" in (info.get("split_mode"), info.get("feature_mode")) or "stub" in info.get("features", []):
            notes.append(f.name)
    return notes


def task03_choice() -> dict:
    f = ROOT / "reports" / "task03" / f"run_info_robomimic_t{T.HEADLINE['robomimic']}.json"
    md = ROOT / "reports" / "task03" / f"decision_robomimic_t{T.HEADLINE['robomimic']}.md"
    if not f.exists():
        return {}
    info = json.loads(f.read_text(encoding="utf-8"))
    lines = md.read_text(encoding="utf-8").splitlines() if md.exists() else []
    rec = next((ln for ln in lines if ln.startswith("**Recommendation")), "")
    # E12 rates detection; E17 rates cost. Both are pre-registered, so the memo shows both, never one alone.
    cost = next((ln for ln in lines if ln.startswith("Best approach for missed-failure weights")), "")
    return {"a5_budget_chosen_on_validation": info.get("a5_budget_chosen_on_validation"), "recommendation": rec,
            "cost": cost}


# ===================================================================== freeze
def freeze_model(dataset: str, tier: str, model_name: str, trials: int) -> dict:
    import joblib
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    model = {"M1_logreg": "logreg", "M2_rf": "rf"}[model_name]
    head = T.HEADLINE[dataset]
    meta, arrays = T.load_can() if dataset == "robomimic" else T.load_real()
    split, split_mode = T.can_splits(meta) if dataset == "robomimic" else T.real_splits(meta)
    if split_mode != "team":
        sys.exit("Refusing to freeze: the team split files are not in data/splits/.")
    steps = head if dataset == "robomimic" else head * T.REAL_HZ
    elig = (meta[f"done_by_step_{head}"] == 0) if dataset == "robomimic" else (meta[f"running_at_{head}s"] == 1)
    use = ((split == "dev") & elig).to_numpy()
    X_all, feat_mode = T.features(dataset, tier, steps, arrays, meta.id)
    if feat_mode != "team":
        sys.exit("Refusing to freeze: the team feature module is not in place (features/build.py).")
    use &= np.isfinite(X_all).all(1)                    # rows the feature module dropped (ended before T)
    X, y, g = X_all[use], meta.y.to_numpy()[use], meta.group.to_numpy()[use]
    info_f = T.OUT / f"run_info_{dataset}.json"
    bal = json.loads(info_f.read_text(encoding="utf-8"))["chosen_balance"][f"{tier}/{model}"] if info_f.exists() else "none"
    fa = T.PRIMARY_FA[dataset]
    params, s_val, y_val, g_val, _ = T.tune(model, X, y, g, bal, fa, trials)      # R7: all development data
    thr = {k: T.threshold_at(s_val, y_val, f) for k, f in T.FA_TARGETS.items()}
    method, _ = T.choose_calibrator(s_val, y_val, g_val)
    cal = (LogisticRegression(C=1e6, max_iter=1000).fit(T._logit(s_val)[:, None], y_val) if method == "platt"
           else IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s_val, y_val))
    final = T.fit(model, params, X, y, bal)
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / f"final_{dataset}_{tier}.joblib"
    joblib.dump({"model": final, "calibration_method": method, "calibrator": cal, "thresholds": thr,
                 "operating_point": T.primary_key(dataset), "dataset": dataset, "tier": tier, "prefix_steps": steps,
                 "model_name": model_name, "params": params, "balance": bal}, path)
    return {"file": str(path.relative_to(ROOT)), "sha256": sha(path), "params": params, "balance": bal,
            "calibration": method, "thresholds": thr, "n_training_attempts": int(use.sum())}


# ======================================================================= memo
def fmt_check(r: dict | None) -> str:
    if not r:
        return "n/a"
    return f"{r['comparison']}: {r['detection_difference']:+.3f} ({r['diff_ci_low']:+.3f} to {r['diff_ci_high']:+.3f}), {r['verdict']}"


def write_memo(results: list[dict], t03: dict, frozen: dict | None, stubs: list[str]) -> None:
    rules_text = __doc__.split("SELECTION RULES (pre-registered)")[1].split("Usage")[0].rstrip()
    lines = ["# Selection memo (task 04)\n",
             f"Generated by `scripts/select_and_freeze.py` on {time.strftime('%Y-%m-%d %H:%M')}. "
             "Uses development results only; the lockbox has not been opened.\n"]
    if stubs:
        lines.append(f"**NOT FINAL: these runs used stand-in splits or features: {', '.join(stubs)}. Rerun after the team files are in.**\n")
    lines += ["## Rules (written Nov 25, before any real result)\n", "```", rules_text, "```\n", "## Decisions\n"]
    for r in results:
        lines.append(f"### {r['dataset']}, {r['tier']} sensors, t = {r['t']}, {r['operating_point']}\n")
        if "error" in r:
            lines.append(f"- Not decided: {r['error']}.\n")
            continue
        lines += ["| Model | Detection at the operating point (dev, unseen folds) |", "|---|---|"]
        lines += [f"| {m} | {v:.3f} |" for m, v in sorted(r["detection"].items(), key=lambda kv: -kv[1])]
        lines += ["", f"- Best ML model (R2): **{r['best_ml']}**.",
                  f"- Chosen by the simplest-adequate rule (R3): **{r['chosen']}** (owner: {OWNER.get(r['chosen'], '?')})."]
        lines += [f"  - Ladder check: {fmt_check(c)}" for c in r["ladder_checks"]]
        if "best_rule" in r:
            lines.append(f"- Best rule (R4, {r['best_rule_chosen_by']}): {r['best_rule']}. Chosen model vs best rule: {fmt_check(r['vs_best_rule'])}.")
            if not r["ml_beats_rule"]:
                lines.append("- **R5: the chosen model does not beat the best rule on development data. Recommendation: deploy the best rule.**")
        fas = r.get("false_alarms", {})
        if fas:
            target = fas["target"]
            parts = [f"{m} {v[0]:.1%} ({v[1]:.1%} to {v[2]:.1%})" for m, v in fas.items() if m != "target"]
            lines.append(f"- False alarms on the development test folds (target {target:.0%}): " + "; ".join(parts) + ".")
            c = fas.get(r["chosen"])
            if c and c[1] > target:
                lines.append(f"- **Note (E24): {r['chosen']}'s false-alarm interval lies above the {target:.0%} target, "
                             "so part of its detection gain is bought with extra false alarms.**")
        elif "best_rule_chosen_by" in r:
            lines.append(f"- Rules: {r['best_rule_chosen_by']}.")
        else:
            lines.append("- Rules: no rule prediction files yet (Rasha), so R4 and R5 cannot be applied.")
        lines.append("")
    if t03:
        rec, cost = t03.get("recommendation", "").replace("**", ""), t03.get("cost", "")
        lines += ["### Simulator sensors (R6, from task 03)\n", f"- Detection (E12): {rec}",
                  f"- Cost (E17, 5% failures, tracking weight 0.2): {cost or 'not found in the task 03 report'}",
                  f"- Adaptive tracking budget chosen on validation folds: {t03.get('a5_budget_chosen_on_validation')}"]
        cost_says_cheap = any(k in cost for k in ("cheap_only", "A5@0.0"))
        if "Always-on" in rec and cost_says_cheap:
            lines += ["- **The two disagree:** full sensors catch more failures, but cheap sensors alone cost less in the "
                      "reference cell. Both are pre-registered results; the team states both and chooses at signing, "
                      "and the README reports the trade-off rather than one side of it."]
        lines += [""]
    lines += ["## Fingerprints (R8)\n", f"- Git commit: `{git_commit()}`"]
    fp = [ROOT / "configs" / "costs_and_bar.json", *sorted(T.SPLITS.glob("*.csv")), *candidate_files()]
    lines += [f"- `{p.relative_to(ROOT)}`: `{sha(p)}`" for p in fp if p.exists()]
    if frozen:
        lines += ["", "## Frozen models\n"]
        for k, v in frozen.items():
            if "file" in v:
                op = T.primary_key(k.split("/")[0])
                lines.append(f"- {k}: `{v['file']}` (sha256 `{v['sha256']}`), trained on {v['n_training_attempts']} "
                             f"development attempts, calibration {v['calibration']}, alarm threshold {v['thresholds'][op]:.4f} ({op})")
            else:
                lines.append(f"- {k}: {v['todo']}")
    lines += ["", "## Signatures\n", "After signing, nothing changes before the lockbox is opened on Dec 1.\n",
              "- Christia: ________ date ____", "- Abdallah: ________ date ____", "- Rasha: ________ date ____", ""]
    MEMO.parent.mkdir(parents=True, exist_ok=True)
    MEMO.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true", help="refit and save the chosen M1/M2 models (needs team splits and features)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing freeze (only before the signatures)")
    ap.add_argument("--trials", type=int, default=30)
    a = ap.parse_args()
    pred = load_predictions()
    results = []
    for ds in sorted(pred.dataset.unique()):
        tiers = ["cheap", "full"] if ds == "robomimic" else ["cheap"]
        results += [select(pred, ds, t) for t in tiers if not pred[(pred.dataset == ds) & (pred.tier == t)].empty]
    stubs = stub_status()
    frozen = None
    if a.freeze:
        if stubs:
            sys.exit(f"Refusing to freeze: stand-in runs found ({', '.join(stubs)}).")
        if FROZEN.exists() and not a.force:
            sys.exit("Already frozen (configs/frozen_model.json). Use --force only before the memo is signed.")
        frozen = {}
        for r in results:
            if "error" in r:
                continue
            k = f"{r['dataset']}/{r['tier']}"
            if r["chosen"] in ("M1_logreg", "M2_rf"):
                frozen[k] = freeze_model(r["dataset"], r["tier"], r["chosen"], a.trials)
            else:
                frozen[k] = {"model_name": r["chosen"], "owner": OWNER.get(r["chosen"]),
                             "todo": f"TODO {OWNER.get(r['chosen'])}: add the frozen {r['chosen']} file under models/ and rerun --freeze --force"}
        FROZEN.write_text(json.dumps({"frozen_on": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(),
                                      "models": frozen}, indent=2, default=str), encoding="utf-8")
    write_memo(results, task03_choice(), frozen, stubs)
    print(f"Memo: {MEMO}" + (f"\nFrozen: {FROZEN}" if frozen else ""))


if __name__ == "__main__":
    main()
