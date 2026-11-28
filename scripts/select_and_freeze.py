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
    Dated note (Nov 27, analysis plan E24, written before E24 ran): on the real arm the candidates also include
        the gripper-feature models from E21 and E24 (M1_logreg_grip, M2_rf_grip, M3_gbt_grip, kept in
        reports/task07/grip/), and the R3 ladder there is
            M1_logreg < M2_rf < M3_gbt < M4_oneclass < M5_seq < M1_logreg_grip < M2_rf_grip < M3_gbt_grip
        (gripper models after every plain model: those features were designed after looking at development
        results). The memo also reports the development false-alarm rate of the chosen model and the best rule,
        and flags it when its 95% interval lies above the target.
    Dated note (Nov 28): Rasha's M5 prediction files are named M5_sequence (PR #16), so "M5_seq" in the ladders above
        means that model; the code uses the file name, otherwise M5 would be left out of the memo without a warning.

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
GRIP_DIR = ROOT / "reports" / "task07" / "grip"        # E21/E24 gripper-feature models (real arm only)
LADDER = ["M1_logreg", "M2_rf", "M3_gbt", "M4_oneclass", "M5_sequence"]   # M5_seq in the rules = Rasha's M5_sequence files
GRIP_LADDER = ["M1_logreg_grip", "M2_rf_grip", "M3_gbt_grip"]
LADDERS = {"robomimic": LADDER, "armnetbench": LADDER + GRIP_LADDER}    # dated note R1/R3 (E24)
OWNER = {"M1_logreg": "Christia", "M2_rf": "Christia", "M3_gbt": "Abdallah", "M4_oneclass": "Rasha", "M5_sequence": "Rasha",
         "M1_logreg_grip": "Christia", "M2_rf_grip": "Christia", "M3_gbt_grip": "Abdallah"}
MARGIN = 0.05
# Choices the rules leave to the team (R6 says the sensor choice is made at signing when E12 and E17 disagree).
# Written Nov 27, before the lockbox; every signature confirms them.
TEAM_CHOICES = [
    "Simulator sensors (Nov 27, proposed by Abdallah, agreed by Christia): cheap sensors with rule R11 is the main "
    "recommendation, because it needs no object tracking and the chosen ML model does not beat R11 (R5). Full "
    "sensors with M2_rf is the option for a cell that can afford object tracking: it catches more failures (E12) "
    "but costs more to run (E17).",
    "Features (Nov 27, E5/E6): unchanged. E6's finding that position-only features beat all features on Can with "
    "full sensors came from development data after the fact; it is reported in the README limitations.",
    "Real arm: M3_gbt_grip, with its higher false-alarm rate stated in words above (Abdallah's review of PR #13).",
    "Cheap sensors, chosen ML model not frozen (Nov 28, proposed by Christia, agreed by Abdallah): R5 says deploy "
    "R11, so the chosen ML model (M5_sequence since Rasha's PR #16) is reported but not frozen; R11's one setting "
    "and threshold, chosen on all development data, are frozen instead.",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        # The memo is the file being written, so its own pending change is not counted (otherwise every regenerated
        # memo would report itself as an uncommitted change).
        memo = MEMO.relative_to(ROOT).as_posix()
        dirty = [ln for ln in subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                             capture_output=True, text=True).stdout.splitlines()
                 if ln[3:].strip().strip('"') != memo]
        return out.stdout.strip() + (" (uncommitted changes present)" if dirty else "")
    except FileNotFoundError:
        return "git not found"


def candidate_files() -> list[Path]:
    """reports/predictions/ plus the E21/E24 gripper-feature models (dated note to R1)."""
    grip = [GRIP_DIR / f"armnetbench_{m}.csv" for m in GRIP_LADDER]
    return sorted(T.PRED_DIR.glob("*.csv")) + [f for f in grip if f.exists()]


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
    ml = [m for m in LADDERS.get(dataset, LADDER) if m in det]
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
    # dated note (E24): development false-alarm rate of the chosen model and the best rule, with a 95% interval
    target = T.PRIMARY_FA[dataset]
    out["false_alarms"] = {}
    for m in [chosen] + ([out["best_rule"]] if out.get("best_rule") else []):
        g = d[(d.model == m) & (d.y == 0)]
        alarms = (g.score > g[f"thr_{key}"]).to_numpy(dtype=float)
        if len(alarms):
            lo, hi = T.boot_ci(lambda i: alarms[i].mean(), len(alarms), rng)
            out["false_alarms"][m] = {"rate": float(alarms.mean()), "ci_low": lo, "ci_high": hi,
                                      "above_target": bool(lo > target), "target": target}
    return out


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
    return {"file": path.relative_to(ROOT).as_posix(), "sha256": sha(path), "params": params, "balance": bal,
            "calibration": method, "thresholds": thr, "n_training_attempts": int(use.sum())}


def freeze_rule(r: dict) -> dict:
    """R5 says deploy the best rule: record it, and the rule's frozen setting and threshold when its owner's code is
    there (Rasha's serving/loop_monitors.py, function freeze_rule(dataset, tier, rule) -> dict). The chosen ML model
    is named but not frozen (team decision, Nov 28)."""
    base = {"deployed": r["best_rule"], "deployed_because": "R5: the chosen ML model does not beat the best rule",
            "chosen_ml": r["chosen"], "chosen_ml_frozen": False, "owner": "Rasha"}
    try:
        sys.path.insert(0, str(ROOT))
        from serving.loop_monitors import freeze_rule as rasha_freeze_rule  # noqa: WPS433
    except (ImportError, AttributeError):
        return {**base, "todo": f"TODO Rasha: record {r['best_rule']}'s setting and 5% threshold chosen on all "
                                "development data (serving/loop_monitors.py freeze_rule), then rerun --freeze --force"}
    return {**base, **rasha_freeze_rule(r["dataset"], r["tier"], r["best_rule"])}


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
        elif "best_rule_chosen_by" in r:
            lines.append(f"- Rules: {r['best_rule_chosen_by']}.")
        else:
            lines.append("- Rules: no rule prediction files yet (Rasha), so R4 and R5 cannot be applied.")
        for m, f in r.get("false_alarms", {}).items():
            flag = " **Above the target: its interval lies above it, so its detection is not at the same false-alarm rate.**" if f["above_target"] else ""
            lines.append(f"- False alarms (dev, unseen folds) of {m}: {f['rate']:.1%} ({f['ci_low']:.1%} to {f['ci_high']:.1%}); "
                         f"target {f['target']:.0%}.{flag}")
        fas, rule = r.get("false_alarms", {}), r.get("best_rule")
        c = fas.get(r["chosen"])
        if (c and rule in fas and c["rate"] > c["target"] and c["rate"] > fas[rule]["rate"]
                and r["detection"][r["chosen"]] > r["detection"][rule]):
            lines.append(f"- **In words:** {r['chosen']} alarms more often than {rule} ({c['rate']:.1%} against "
                         f"{fas[rule]['rate']:.1%}, target {c['target']:.0%}), so part of its extra detection comes from "
                         "alarming more, not only from seeing failures better. The lockbox reports both rates.")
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
    lines += ["## Team choices at signing (not made by a rule)\n"] + [f"- {c}" for c in TEAM_CHOICES] + [""]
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
            elif "deployed" in v:
                extra = v.get("todo") or ", ".join(f"{a}: {v[a]}" for a in ("setting", "threshold", "frozen_by") if a in v)
                lines.append(f"- {k}: deploy rule **{v['deployed']}** ({v['deployed_because']}); chosen ML "
                             f"{v['chosen_ml']} reported, not frozen (team decision, Nov 28). {extra}")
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
        # Read the commit before anything is written: the freeze rewrites configs/frozen_model.json and the model
        # files itself, and those writes must not be reported as uncommitted changes (bug seen Nov 28).
        commit_at_freeze = git_commit()
        frozen = {}
        for r in results:
            if "error" in r:
                continue
            k = f"{r['dataset']}/{r['tier']}"
            if r.get("best_rule") and not r.get("ml_beats_rule"):
                # Team decision, Nov 28: when R5 says deploy the rule, the chosen ML model is reported but not frozen
                # (nothing deploys it); the rule's one setting and threshold, chosen on all development data, are.
                frozen[k] = freeze_rule(r)
            elif r["chosen"] in ("M1_logreg", "M2_rf"):
                frozen[k] = freeze_model(r["dataset"], r["tier"], r["chosen"], a.trials)
            elif r["chosen"] == "M3_gbt_grip" and (ROOT / "scripts" / "freeze_gbt_grip.py").exists():
                import freeze_gbt_grip                 # Abdallah's freeze (PR #14): same recipe and bundle format
                frozen[k] = freeze_gbt_grip.freeze(a.trials)
            else:
                frozen[k] = {"model_name": r["chosen"], "owner": OWNER.get(r["chosen"]),
                             "todo": f"TODO {OWNER.get(r['chosen'])}: add the frozen {r['chosen']} file under models/ and rerun --freeze --force"}
        FROZEN.write_text(json.dumps({"frozen_on": time.strftime("%Y-%m-%d %H:%M"), "git_commit": commit_at_freeze,
                                      "models": frozen}, indent=2, default=str), encoding="utf-8")
    write_memo(results, task03_choice(), frozen, stubs)
    print(f"Memo: {MEMO}" + (f"\nFrozen: {FROZEN}" if frozen else ""))


if __name__ == "__main__":
    main()
