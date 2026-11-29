"""The one-time lockbox run (Checklist 10, Dec 1): E1, E2, E17 and E18 only, with the frozen models and rules.

What it computes (experiments/analysis_plan.md, "Lockbox" in the shared definitions, and the four entries):
    E1   real arm, the 2 lockbox policies, 5 s, 10% false alarms: the frozen M3_gbt_grip against the best rule R1
         (per-task thresholds), paired bootstrap of the detection difference, ROC-AUC with DeLong; secondary:
         detection at the deployment bar's false-alarm rate (2.1%).
    E2   simulator, 2.25 s, 5% false alarms, two panels that are never pooled (dated note, Nov 28):
             A (headline)  the unseen checkpoints 8 and 11
             B (secondary) the held-out attempts of checkpoints 7, 9, 10 and 12 ("same checkpoints, held-out attempts")
         every monitor the memo deploys or compares: R11 (cheap, deployed), M2_rf (full, deployed), R5 (full, best
         rule), and the ML-vs-rule comparison M2_rf - R5; precision after reweighting to 5%, 10%, 20% failures.
    E17  share of the no-monitor cost each monitor removes (10 : 1 : 0.2 at 5%, 10%, 20% failures) and whether the
         ranking holds over the missed-failure weights 5 to 20 (evaluation/costs.py).
    E18  deployment-bar verdict (evaluation.costs.bootstrap_bar) for the deployed monitors, with the saved share
         from E16 (reports/e16/saved.csv, "all failures" row of each model), read when the script runs.

Models and thresholds: exactly what the signed memo froze (configs/frozen_model.json, SHA-256 checked). Rules are not
in that file except R11, so R1 and R5 are rebuilt the way R11 was frozen (memo R7, serving/loop_monitors.choose_rule):
setting by leave-one-group-out detection on ALL development data, thresholds on those left-out scores of the
development successes (per task on the real arm), then fitted on all development data. R11 rebuilt this way must equal
its frozen entry exactly, otherwise the script stops. Nothing is fitted, tuned or thresholded on lockbox data.

Safety (Abdallah's review, Nov 29):
    * The default is a DRY RUN on development data: the same code end to end, results written to
      reports/lockbox_dryrun/. Those numbers are in-sample (the frozen models were trained on these attempts), so they
      only show that the pipeline works. In a dry run no lockbox attempt is selected or scored.
    * Reading the lockbox needs --open-lockbox. Before reading anything it checks: clean git tree on branch main, all
      three memo signatures, model and fingerprinted files unchanged, and no reports/lockbox/OPENED.json. It then
      writes OPENED.json (date, commit, who) BEFORE scoring, so even a crash counts as the one opening, and refuses
      every later run. Commit reports/lockbox/ right after the run.

Usage (project folder, virtual environment active):
    python scripts/lockbox_run.py                    dry run on development data (safe, any time)
    python scripts/lockbox_run.py --open-lockbox     Dec 1 only, together, from a clean main
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from evaluation import costs as C  # noqa: E402
from features.build import build_features, load_prefix, summarise  # noqa: E402
from models.rules import RULES, Prefix  # noqa: E402
from task03_rules import detection, dev_prefix, task_thresholds, thr_for  # noqa: E402

FROZEN = ROOT / "configs" / "frozen_model.json"
COSTS = ROOT / "configs" / "costs_and_bar.json"
MEMO = ROOT / "reports" / "selection_memo.md"
SPLITS = ROOT / "data" / "splits"
PROC = ROOT / "data" / "processed"
E16_SAVED = ROOT / "reports" / "e16" / "saved.csv"
OUT_OPEN = ROOT / "reports" / "lockbox"
OUT_DRY = ROOT / "reports" / "lockbox_dryrun"
MARKER = OUT_OPEN / "OPENED.json"

CFG = json.loads(COSTS.read_text(encoding="utf-8"))
N_BOOT, SEED = CFG["bootstrap"]["resamples"], CFG["bootstrap"]["seed"]
REF_RATES = CFG["reference_failure_rates"]
GRID = CFG["sensitivity_grid"]
HZ = 20
REAL_T, CAN_T = 5, 45                              # headline checks: real arm 5 s, Can step 45 (2.25 s)
PRIMARY = {"armnetbench": "fa10", "robomimic": "fa05"}
KEYS = ("fa05", "fa10", "fa20", "bar")
BEST_RULE = {("armnetbench", "cheap"): "R1", ("robomimic", "cheap"): "R11", ("robomimic", "full"): "R5"}  # memo, R4
LOCKBOX_POLICIES = {"molmoact2", "grootn1.7"}
PANELS = {"A": ("unseen checkpoints 8 and 11 (headline)", (8, 11)),
          "B": ("same checkpoints, held-out attempts (7, 9, 10, 12; secondary)", (7, 9, 10, 12))}
DRY_PANELS = {"A": (7, 9), "B": (10, 12)}         # dry run only: two dev groups, so both panels' code runs


# ================================================================ checks before anything is read
def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return ""


def preflight(open_lockbox: bool) -> dict:
    """Integrity checks; in --open-lockbox mode any problem stops the run before a lockbox row is selected."""
    problems, notes = [], []
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))["models"]
    for key in ("armnetbench/cheap", "robomimic/full"):
        e = frozen[key]
        if sha(ROOT / e["file"]) != e["sha256"]:
            problems.append(f"{e['file']} does not match its SHA-256 in configs/frozen_model.json")
    memo = MEMO.read_text(encoding="utf-8")
    signed = re.findall(r"^- \w+: .+✓ date", memo.split("## Signatures")[-1], flags=re.M)
    if len(signed) < 3:
        problems.append(f"the selection memo has {len(signed)} of 3 signatures")
    # Files fingerprinted in the memo (R8) that this run reads: the cost config and the split files.
    for name, h in re.findall(r"- `([^`]+)`: `([0-9a-f]{64})`", memo):
        p = ROOT / name.replace("\\", "/")
        if p.name in {"costs_and_bar.json", "armnetbench_splits.csv", "robomimic_splits.csv"}:
            if not p.exists():
                problems.append(f"{p.relative_to(ROOT)} is missing")
            elif sha(p) != h:
                problems.append(f"{p.relative_to(ROOT)} differs from its fingerprint in the memo "
                                "(line endings? check `git diff` and .gitattributes)")
            else:
                notes.append(f"{p.relative_to(ROOT).as_posix()} matches the memo fingerprint")
    # Shape of the lockbox, from the split files only (attempt counts and policy names, no outcome and no reading),
    # checked here so that a wrong split file stops the run before anything is opened.
    sp_r = pd.read_csv(SPLITS / "armnetbench_splits.csv")
    pol = set(sp_r[sp_r.split == "lockbox"].policy_type)
    if pol != LOCKBOX_POLICIES:
        problems.append(f"real-arm lockbox policies are {sorted(pol)}, expected {sorted(LOCKBOX_POLICIES)}")
    sp_s = pd.read_csv(SPLITS / "robomimic_splits.csv")
    # Nov 28 note: all 300 attempts of each unseen checkpoint (8, 11) and 60 held-out attempts of each of 7, 9, 10, 12.
    for panel, per_ck in (("A", 300), ("B", 60)):
        for ck in PANELS[panel][1]:
            n = int(((sp_s.split == "lockbox") & (sp_s.checkpoint == ck)).sum())
            if n != per_ck:
                problems.append(f"simulator panel {panel}, checkpoint {ck}: {n} lockbox attempts, expected {per_ck}")
    commit, branch = git("rev-parse", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if open_lockbox:
        if MARKER.exists():
            problems.append(f"{MARKER.relative_to(ROOT)} exists: the lockbox was already opened "
                            f"({json.loads(MARKER.read_text(encoding='utf-8')).get('opened_on')}). It is opened once.")
        if branch != "main":
            problems.append(f"on branch {branch!r}, not main")
        if dirty:
            problems.append("uncommitted changes:\n      " + dirty.replace("\n", "\n      "))
    return {"problems": problems, "notes": notes, "commit": commit, "branch": branch, "dirty": bool(dirty)}


# ================================================================ which attempts
def real_ids(open_lockbox: bool) -> pd.DataFrame:
    sp = pd.read_csv(SPLITS / "armnetbench_splits.csv").set_index("episode_index")
    meta = pd.read_csv(PROC / "armnetbench_episodes_clean.csv").set_index("episode_index")
    target = sp[sp.split == ("lockbox" if open_lockbox else "dev")]
    n_all = len(target)
    target = target[meta.loc[target.index, f"running_at_{REAL_T}s"].to_numpy() == 1]
    return target.assign(y=1 - target.success, n_before_running_filter=n_all)


def sim_ids(open_lockbox: bool, panel: str) -> pd.DataFrame:
    sp = pd.read_csv(SPLITS / "robomimic_splits.csv").set_index("demo")
    meta = pd.read_csv(PROC / "robomimic_attempts_clean.csv").set_index("demo")
    if open_lockbox:
        target = sp[(sp.split == "lockbox") & sp.checkpoint.isin(PANELS[panel][1])]
    else:
        target = sp[(sp.split == "dev") & sp.checkpoint.isin(DRY_PANELS[panel])]
    n_all = len(target)
    target = target[meta.loc[target.index, f"done_by_step_{CAN_T}"].to_numpy() == 0]
    return target.assign(y=1 - target.success, n_before_running_filter=n_all)


def no_lockbox(df: pd.DataFrame, dry: bool) -> None:
    if dry and (df.split != "dev").any():
        raise AssertionError("dry run selected a non-development attempt")


# ================================================================ frozen ML models
def frozen_bundle(key: str) -> dict:
    import joblib

    e = json.loads(FROZEN.read_text(encoding="utf-8"))["models"][key]
    p = ROOT / e["file"]
    if sha(p) != e["sha256"]:
        sys.exit(f"{p.name} does not match configs/frozen_model.json: refusing to use it")
    b = joblib.load(p)
    for k in KEYS:
        if abs(b["thresholds"][k] - e["thresholds"][k]) > 1e-12:
            sys.exit(f"{p.name}: threshold {k} differs from configs/frozen_model.json")
    return b


def score_real_ml(ids: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray]:
    from task07_gbt import gripper_features

    b = frozen_bundle("armnetbench/cheap")
    steps = b["prefix_steps"]
    F = np.hstack([build_features("armnetbench", "cheap", steps).reindex(ids).to_numpy(dtype=float),
                   gripper_features(steps, pd.Series(ids))])
    ok = np.isfinite(F).all(1)
    s = np.full(len(ids), np.nan)
    s[ok] = b["model"].predict_proba(F[ok])[:, 1]
    return s, {k: b["thresholds"][k] for k in KEYS}, ok


def score_sim_full(ids: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray]:
    b = frozen_bundle("robomimic/full")
    if (b["dataset"], b["tier"], b["model_name"], b["prefix_steps"]) != ("robomimic", "full", "M2_rf", CAN_T):
        sys.exit("models/final_robomimic_full.joblib is not M2_rf at step 45")
    F = build_features("robomimic", "full", CAN_T).reindex(ids).to_numpy(dtype=float)
    ok = np.isfinite(F).all(1)
    s = np.full(len(ids), np.nan)
    s[ok] = b["model"].predict_proba(F[ok])[:, 1]
    return s, {k: b["thresholds"][k] for k in KEYS}, ok


# ================================================================ rules, rebuilt from development data only
def rebuild_rule(dataset: str, tier: str, rid: str) -> dict:
    """Setting by leave-one-group-out detection on all development data, thresholds on those left-out success scores
    (per task on the real arm), then fitted on all development data: the recipe R11 was frozen with."""
    t = REAL_T if dataset == "armnetbench" else CAN_T
    per_task = dataset == "armnetbench"
    rule, key = RULES[rid], PRIMARY[dataset]
    P, y, folds = dev_prefix(dataset, tier, t)
    g = folds["fold_unseen"].astype(str).to_numpy()
    best = None
    for params in rule.grid_for(dataset):
        oof = np.full(len(y), np.nan)
        for k in np.unique(g):
            tr, te = np.flatnonzero(g != k), np.flatnonzero(g == k)
            oof[te] = rule.score(rule.fit(P, tr, y[tr], params, per_task), P, te)
        thr = task_thresholds(oof, y, P.task, per_task)
        det = detection(oof, y, P.task, thr, key)
        if best is None or det > best[0] + 1e-12:
            best = (det, params, thr)
    det, params, thr = best
    state = rule.fit(P, np.arange(len(y)), y, params, per_task)
    out = {"rule": rid, "dataset": dataset, "tier": tier, "params": params, "thresholds": thr, "state": state,
           "direction": rule.describe(state)["direction"], "validation_detection": det, "per_task": per_task,
           "n_dev": len(y)}
    if (dataset, tier, rid) == ("robomimic", "cheap", "R11"):
        fz = json.loads(FROZEN.read_text(encoding="utf-8"))["models"]["robomimic/cheap"]
        if (fz["setting"] != params or fz["direction"] != out["direction"]
                or abs(fz["threshold"] - thr[None]["fa05"]) > 1e-12):
            sys.exit(f"R11 rebuilt as {params}, {out['direction']}, {thr[None]['fa05']!r}, but the freeze is "
                     f"{fz['setting']}, {fz['direction']}, {fz['threshold']!r}: refusing to continue")
        out["matches_frozen_entry"] = True
    return out


def score_rule(r: dict, target: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Scores of the target attempts (their own prefixes only) and per-attempt thresholds for every key."""
    ds, tier = r["dataset"], r["tier"]
    steps = REAL_T * HZ if ds == "armnetbench" else CAN_T
    kept, X, ch = load_prefix(ds, tier, steps)
    pos = {k: i for i, k in enumerate(kept)}
    rows = np.array([pos[i] for i in target.index])
    task = target.task.to_numpy() if ds == "armnetbench" else np.full(len(target), "Can")
    P = Prefix(dataset=ds, tier=tier, steps=steps, hz=HZ, ids=target.index.to_numpy(), X=X[rows], channels=ch,
               task=task)
    P.summaries = summarise(P.X, ch)
    s = RULES[r["rule"]].score(r["state"], P, np.arange(len(target)))
    return s, {k: thr_for(r["thresholds"], task, k) for k in KEYS}


# ================================================================ statistics
def boot_idx(n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(SEED)
    return [rng.integers(0, n, n) for _ in range(N_BOOT)]


def rate(a: np.ndarray, y: np.ndarray, cls: int) -> float:
    m = y == cls
    return float(a[m].mean()) if m.any() else float("nan")


def ci(vals) -> list[float]:
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def auc(s: np.ndarray, y: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def delong(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict:
    """DeLong test of two correlated ROC-AUCs on the same attempts (the plan's test for AUC differences)."""
    pos, neg = y == 1, y == 0
    v10, v01, aucs = [], [], []
    for s in (s1, s2):
        P, N = s[pos], s[neg]
        psi = (P[:, None] > N[None, :]) + 0.5 * (P[:, None] == N[None, :])
        v10.append(psi.mean(1))
        v01.append(psi.mean(0))
        aucs.append(float(psi.mean()))
    S = np.cov(np.vstack(v10)) / pos.sum() + np.cov(np.vstack(v01)) / neg.sum()
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / math.sqrt(var) if var > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    return {"auc_a": aucs[0], "auc_b": aucs[1], "difference": aucs[0] - aucs[1], "z": z, "p": p}


def describe(name: str, s: np.ndarray, thr: dict, y: np.ndarray, key: str, tracking: float) -> dict:
    """Detection and false-alarm rate at every key, with bootstrap intervals at the operating point."""
    alarms = {k: (s > thr[k]) for k in KEYS}
    a = alarms[key]
    B = boot_idx(len(y))
    out = {"monitor": name, "n": int(len(y)), "n_failures": int(y.sum()), "n_successes": int((1 - y).sum()),
           "roc_auc": auc(s, y), "tracking_share": tracking, "operating_point": key,
           "detection": rate(a, y, 1), "detection_ci": ci([rate(a[i], y[i], 1) for i in B]),
           "false_alarm_rate": rate(a, y, 0), "false_alarm_ci": ci([rate(a[i], y[i], 0) for i in B])}
    for k in KEYS:
        out[f"detection_{k}"], out[f"false_alarm_rate_{k}"] = rate(alarms[k], y, 1), rate(alarms[k], y, 0)
    for pi in REF_RATES:
        tp, fp = out["detection"] * pi, out["false_alarm_rate"] * (1 - pi)
        out[f"precision_at_{int(pi * 100)}pct"] = tp / (tp + fp) if tp + fp > 0 else float("nan")
    out["_alarm"] = a.astype(int)
    return out


def paired(ma: dict, mb: dict, y: np.ndarray) -> dict:
    """Paired bootstrap of detection(a) - detection(b) on the same attempts; plan's 'beats' / 'clearly beats'."""
    a, b = ma["_alarm"], mb["_alarm"]
    d = lambda i: rate(a[i], y[i], 1) - rate(b[i], y[i], 1)  # noqa: E731
    d0, (lo, hi) = d(np.arange(len(y))), ci([d(i) for i in boot_idx(len(y))])
    A, Bn = ma["monitor"], mb["monitor"]
    verdict = (f"{A} clearly beats {Bn}" if lo > 0 and d0 >= 0.05 else f"{A} beats {Bn}" if lo > 0
               else f"{Bn} beats {A}" if hi < 0 else "no clear difference")
    return {"comparison": f"{A} - {Bn}", "difference": d0, "ci": [lo, hi], "verdict": verdict}


# ================================================================ E17 and E18
def e17(monitors: list[dict]) -> dict:
    w0 = C.load_config(COSTS)["weights"]
    rows = []
    for m in monitors:
        tr = m["tracking_share"]
        for pi in REF_RATES:
            rows.append({"monitor": m["monitor"], "failure_rate": pi, "missed_failure": w0.missed_failure,
                         "tracking_request": w0.tracking_request,
                         "saving": C.cost_saving(m["detection"], m["false_alarm_rate"], pi, w0, tr, tr)})
        for wm in GRID["missed_failure"]:
            for wt in GRID["tracking_request"]:
                w = C.Weights(missed_failure=wm, false_alarm=1.0, tracking_request=wt)
                rows.append({"monitor": m["monitor"], "failure_rate": 0.05, "missed_failure": wm,
                             "tracking_request": wt,
                             "saving": C.cost_saving(m["detection"], m["false_alarm_rate"], 0.05, w, tr, tr)})
    df = pd.DataFrame(rows).drop_duplicates()
    g = df[(df.failure_rate == 0.05) & (df.tracking_request == 0.2)]
    rank = {wm: list(g[g.missed_failure == wm].sort_values("saving", ascending=False).monitor)
            for wm in GRID["missed_failure"]}
    robust_ws = GRID["robust_if_holds_for_missed_failure"]
    robust = all(rank[w] == rank[robust_ws[0]] for w in robust_ws)
    return {"table": df, "ranking": rank, "robust": robust}


def saved_share(dataset: str, tier: str, model: str) -> tuple[float, str]:
    if not E16_SAVED.exists():
        return 1.0, "reports/e16/saved.csv missing: 1.0 used, which favours the monitor"
    sv = pd.read_csv(E16_SAVED)
    r = sv[(sv.dataset == dataset) & (sv.tier == tier) & (sv.model == model) & (sv.failures == "all failures")]
    if r.empty:
        return 1.0, f"no E16 row for {model}: 1.0 used, which favours the monitor"
    r = r.iloc[0]
    return float(r.saved_share_of_caught), (f"E16 {model}, all failures, abort {r.abort_s:g} s: "
                                            f"{r.saved_share_of_caught:.3f}" + (" (upper bound)" if r.upper_bound else ""))


def e18(m: dict, y: np.ndarray, dataset: str, tier: str, model: str) -> dict:
    cfg = C.load_config(COSTS)
    share, src = saved_share(dataset, tier, model)
    r = C.bootstrap_bar(y, m["_alarm"], cfg["cell"], cfg["bar"], share, N_BOOT, SEED)
    return {"monitor": m["monitor"], "saved_share": share, "saved_share_source": src, **r}


# ================================================================ plots and writing
def plot(path: Path, curves: list[tuple[str, np.ndarray, dict]], y: np.ndarray, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for name, s, m in curves:
        fpr, tpr, _ = roc_curve(y, s)
        line, = ax.plot(fpr, tpr, label=f"{name} (AUC {m['roc_auc']:.2f})")
        (dl, dh), (fl, fh) = m["detection_ci"], m["false_alarm_ci"]
        ax.add_patch(plt.Rectangle((fl, dl), fh - fl, dh - dl, alpha=0.2, color=line.get_color()))
        ax.plot(m["false_alarm_rate"], m["detection"], "o", color=line.get_color())
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set(xlabel="false-alarm rate", ylabel="detection (failures caught)", title=title, xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_bar(path: Path, rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bar = C.load_config(COSTS)["bar"]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    xmax = max(10.0, max(r["false_alarms_ci"][1] for r in rows) * 1.1)
    ymax = max(20.0, max(r["resets_ci"][1] for r in rows) * 1.1)
    ax.add_patch(plt.Rectangle((0, bar.min_resets_prevented_per_shift), bar.max_false_alarms_per_hour,
                               ymax, color="green", alpha=0.12, label="pass region"))
    for r in rows:
        (fl, fh), (rl, rh) = r["false_alarms_ci"], r["resets_ci"]
        p = ax.errorbar(r["false_alarms_per_hour"], r["resets_prevented_per_shift"],
                        xerr=[[r["false_alarms_per_hour"] - fl], [fh - r["false_alarms_per_hour"]]],
                        yerr=[[r["resets_prevented_per_shift"] - rl], [rh - r["resets_prevented_per_shift"]]],
                        fmt="o", capsize=3, label=f"{r['monitor']}: {r['verdict']}")
    ax.set(xlabel="false alarms per hour (reference cell)", ylabel="resets prevented per 8-h shift",
           xlim=(0, xmax), ylim=(0, ymax), title="E18: deployment bar")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def mline(m: dict) -> str:
    (dl, dh), (fl, fh) = m["detection_ci"], m["false_alarm_ci"]
    return (f"| {m['monitor']} | {m['n']} ({m['n_failures']} failed) | {pct(m['detection'])} ({pct(dl)} to {pct(dh)}) | "
            f"{pct(m['false_alarm_rate'])} ({pct(fl)} to {pct(fh)}) | {m['roc_auc']:.3f} | {pct(m['detection_bar'])} | "
            + " | ".join(f"{100 * m[f'precision_at_{int(p * 100)}pct']:.0f}%" for p in REF_RATES) + " |")


HEAD = ("| Monitor | Attempts | Detection (95% CI) | False alarms (95% CI) | ROC-AUC | Detection at the bar's 2.1% | "
        + " | ".join(f"Precision at {int(p * 100)}% failures" for p in REF_RATES) + " |\n|" + "---|" * (6 + len(REF_RATES)))


def clean(d):
    if isinstance(d, dict):
        return {("pooled" if k is None else str(k)): clean(v) for k, v in d.items()
                if not str(k).startswith("_") and k != "state"}
    if isinstance(d, (list, tuple)):
        return [clean(v) for v in d]
    if isinstance(d, np.bool_):
        return bool(d)
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (np.floating,)):
        return float(d)
    if isinstance(d, pd.DataFrame):
        return d.to_dict(orient="records")
    return d


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--open-lockbox", action="store_true", help="read the lockbox (once, Dec 1, from a clean main)")
    ap.add_argument("--yes", action="store_true", help="skip the typed confirmation (not recommended)")
    a = ap.parse_args()
    opening = a.open_lockbox
    dry = not opening
    t0 = time.time()

    pre = preflight(opening)
    for n in pre["notes"]:
        print("ok   ", n)
    if pre["problems"]:
        print("\n".join("PROBLEM " + p for p in pre["problems"]))
        if opening:
            sys.exit("Refusing to open the lockbox. Nothing was read.")
        print("(dry run continues; these would stop --open-lockbox)\n")
    if opening:
        if not a.yes and input("This reads the lockbox. It can be done once. Type OPEN to continue: ").strip() != "OPEN":
            sys.exit("Not opened. Nothing was read.")
        OUT_OPEN.mkdir(parents=True, exist_ok=True)
        MARKER.write_text(json.dumps({"opened_on": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": pre["commit"],
                                      "branch": pre["branch"], "by": getpass.getuser(), "status": "started"},
                                     indent=1), encoding="utf-8")
        print(f"wrote {MARKER.relative_to(ROOT)} before reading: the lockbox counts as opened from now on")
    out = OUT_OPEN if opening else OUT_DRY
    out.mkdir(parents=True, exist_ok=True)
    mode = "LOCKBOX" if opening else "DRY RUN on development data (in-sample: a pipeline check, not a result)"
    print(f"\n== {mode}")

    # ---- rules rebuilt from development data (same in both modes)
    rules = {k: rebuild_rule(*k, v) for k, v in BEST_RULE.items()}
    for k, r in rules.items():
        print(f"rule {r['rule']} ({k[0]}/{k[1]}): setting {r['params']}, {r['direction']}, validation detection "
              f"{r['validation_detection']:.3f}" + (", matches the frozen R11" if r.get("matches_frozen_entry") else ""))

    res = {"mode": "lockbox" if opening else "dry_run", "run_on": time.strftime("%Y-%m-%d %H:%M"),
           "git_commit": pre["commit"], "branch": pre["branch"], "uncommitted_changes": pre["dirty"],
           "preflight_problems": pre["problems"], "rules": {f"{k[0]}/{k[1]}": clean(v) for k, v in rules.items()}}
    scores = []

    # ---- E1, real arm
    tg = real_ids(opening)
    no_lockbox(tg, dry)
    s_ml, thr_ml, ok = score_real_ml(tg.index.to_numpy())
    tg, s_ml = tg[ok], s_ml[ok]
    s_r1, thr_r1 = score_rule(rules[("armnetbench", "cheap")], tg)
    y = tg.y.to_numpy()
    m_ml = describe("M3_gbt_grip", s_ml, thr_ml, y, "fa10", 0.0)
    m_r1 = describe("R1", s_r1, thr_r1, y, "fa10", 0.0)
    per_policy = []
    for pname in sorted(set(tg.policy_type)):
        msk = (tg.policy_type == pname).to_numpy()
        for name, s, thr in (("M3_gbt_grip", s_ml, thr_ml), ("R1", s_r1, thr_r1)):
            a_ = s[msk] > (thr["fa10"] if np.isscalar(thr["fa10"]) else thr["fa10"][msk])
            per_policy.append({"policy": pname, "monitor": name, "n": int(msk.sum()), "n_failures": int(y[msk].sum()),
                               "detection": rate(a_, y[msk], 1), "false_alarm_rate": rate(a_, y[msk], 0)})
    e1 = {"policies": sorted(set(tg.policy_type)), "n_attempts_before_5s_filter": int(tg.n_before_running_filter.iloc[0]),
          "monitors": [m_ml, m_r1], "paired": paired(m_ml, m_r1, y), "delong": delong(y, s_ml, s_r1),
          "per_policy": per_policy,
          "not_reported": "the plan's secondary panel at 2, 4, 6 and 8 s: the frozen model checks at 5 s only, so "
                          "other times would need models that were never frozen"}
    plot(out / "e1_curves.png", [("M3_gbt_grip", s_ml, m_ml), ("R1", s_r1, m_r1)], y,
         f"E1 real arm, 5 s ({'lockbox' if opening else 'dry run'})")
    scores.append(pd.DataFrame({"experiment": "E1", "id": tg.index.astype(str), "y": y, "M3_gbt_grip": s_ml, "R1": s_r1}))
    res["E1"] = clean(e1)
    print(f"E1: M3_gbt_grip {pct(m_ml['detection'])} vs R1 {pct(m_r1['detection'])} at 10% false alarms -> "
          f"{e1['paired']['verdict']} ({e1['paired']['difference']:+.3f}, {e1['paired']['ci'][0]:+.3f} to "
          f"{e1['paired']['ci'][1]:+.3f})")

    # ---- E2, simulator, two panels, never pooled
    res["E2"], sim_head = {}, None
    for panel in ("A", "B"):
        tg2 = sim_ids(opening, panel)
        no_lockbox(tg2, dry)
        s_rf, thr_rf, ok2 = score_sim_full(tg2.index.to_numpy())
        tg2, s_rf = tg2[ok2], s_rf[ok2]
        s_r5, thr_r5 = score_rule(rules[("robomimic", "full")], tg2)
        s_r11, thr_r11 = score_rule(rules[("robomimic", "cheap")], tg2)
        y2 = tg2.y.to_numpy()
        mons = [describe("R11 (cheap, deployed)", s_r11, thr_r11, y2, "fa05", 0.0),
                describe("M2_rf (full, deployed)", s_rf, thr_rf, y2, "fa05", 1.0),
                describe("R5 (full, best rule)", s_r5, thr_r5, y2, "fa05", 1.0)]
        p2 = {"checkpoints": sorted(int(c) for c in set(tg2.checkpoint)),
              "label": PANELS[panel][0] if opening else f"dry-run stand-in, dev checkpoints {DRY_PANELS[panel]}",
              "n_attempts_before_2.25s_filter": int(tg2.n_before_running_filter.iloc[0]),
              "monitors": mons, "paired_ml_vs_rule": paired(mons[1], mons[2], y2),
              "delong_ml_vs_rule": delong(y2, s_rf, s_r5),
              "not_reported": "the cheap-sensor ML model and the adaptive monitor A5: the memo deploys R11 there and "
                              "the chosen cheap ML model (M5_sequence) was not frozen (team decision, Nov 28); the "
                              "chosen A5 budget was 0, i.e. cheap sensors only"}
        plot(out / f"e2_panel{panel}_curves.png", [(m["monitor"].split(" ")[0], s, m) for m, s in
                                                   zip(mons, (s_r11, s_rf, s_r5))], y2,
             f"E2 panel {panel}, 2.25 s ({'lockbox' if opening else 'dry run'})")
        scores.append(pd.DataFrame({"experiment": f"E2{panel}", "id": tg2.index.astype(str), "y": y2,
                                    "R11": s_r11, "M2_rf": s_rf, "R5": s_r5}))
        res["E2"][panel] = clean(p2)
        if panel == "A":
            sim_head = (mons, y2)
        print(f"E2 panel {panel}: M2_rf {pct(mons[1]['detection'])} vs R5 {pct(mons[2]['detection'])}, R11 "
              f"{pct(mons[0]['detection'])} at 5% false alarms -> {p2['paired_ml_vs_rule']['verdict']}")

    # ---- E17 (cost) and E18 (deployment bar)
    real17, sim17 = e17([m_ml, m_r1]), e17(sim_head[0])
    res["E17"] = {"real_arm": clean(real17), "simulator_panel_A": clean(sim17)}
    bar_rows = [e18(m_ml, y, "armnetbench", "cheap", "M3_gbt_grip"),
                e18(sim_head[0][0], sim_head[1], "robomimic", "cheap", "R11"),
                e18(sim_head[0][1], sim_head[1], "robomimic", "full", "M2_rf")]
    bar_rows[1]["monitor"], bar_rows[2]["monitor"] = "R11 (simulator, panel A)", "M2_rf (simulator, panel A)"
    res["E18"] = clean(bar_rows)
    plot_bar(out / "e18_bar.png", bar_rows)
    pd.concat(scores, ignore_index=True).to_csv(out / "scores.csv", index=False, lineterminator="\n")

    (out / "results.json").write_text(json.dumps(clean(res), indent=1, default=str), encoding="utf-8")
    write_markdown(out, res, e1, real17, sim17, bar_rows, opening)
    if opening:
        mk = json.loads(MARKER.read_text(encoding="utf-8"))
        mk.update({"status": "finished", "finished_on": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "results_sha256": sha(out / "results.json")})
        MARKER.write_text(json.dumps(mk, indent=1), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}/ (RESULT.md, model_card_block.md, results.json, scores.csv, plots) in "
          f"{time.time() - t0:.0f} s")
    if opening:
        print("Commit reports/lockbox/ now (including OPENED.json). The script will refuse to run again.")


def write_markdown(out: Path, res: dict, e1: dict, real17: dict, sim17: dict, bars: list, opening: bool) -> None:
    banner = ("**Lockbox run** (opened once; `reports/lockbox/OPENED.json`)." if opening else
              "**DRY RUN on development data. These numbers are in-sample (the frozen models were trained on these "
              "attempts) and are NOT results.** They only show that the lockbox pipeline runs end to end. "
              "No lockbox attempt was selected or scored.")
    L = [f"# Lockbox run: E1, E2, E17, E18", "", banner, "",
         f"Run {res['run_on']}, commit `{res['git_commit']}` on `{res['branch']}`"
         + (" (uncommitted changes present)" if res["uncommitted_changes"] else "") + ". Frozen models from "
         "`configs/frozen_model.json` (SHA-256 checked); rules R1 and R5 rebuilt from development data by the recipe R11 "
         "was frozen with (R11 rebuilt and checked equal to its frozen entry). Nothing fitted or thresholded here.", ""]
    if res["preflight_problems"]:
        L += ["**Preflight problems (would stop `--open-lockbox`):**", ""] + [f"- {p}" for p in res["preflight_problems"]] + [""]
    p = e1["paired"]
    L += ["## E1. Real arm, unseen policies (headline)", "",
          f"Policies: {', '.join(e1['policies'])}. Check at 5 s, 10% false-alarm target. Attempts still running at 5 s.", "",
          HEAD] + [mline(m) for m in e1["monitors"]] + ["",
          f"- **Paired difference, M3_gbt_grip - R1:** {100 * p['difference']:+.1f} points "
          f"({100 * p['ci'][0]:+.1f} to {100 * p['ci'][1]:+.1f}), **{p['verdict']}**.",
          f"- ROC-AUC {e1['delong']['auc_a']:.3f} vs {e1['delong']['auc_b']:.3f} (DeLong p = {e1['delong']['p']:.3g}).",
          f"- Not reported: {e1['not_reported']}.", "", "Per policy (detection / false alarms):", "",
          "| Policy | Monitor | Attempts | Detection | False alarms |", "|---|---|---|---|---|"]
    L += [f"| {r['policy']} | {r['monitor']} | {r['n']} | {pct(r['detection'])} | {pct(r['false_alarm_rate'])} |"
          for r in e1["per_policy"]]
    L += ["", "![E1](e1_curves.png)", "",
          "Dots with shaded boxes: each monitor's operating point with its 95% box. R1's dot can sit off its curve: the "
          "curve pools all tasks, while R1 is given a threshold per task.", ""]
    for panel in ("A", "B"):
        p2 = res["E2"][panel]
        q = p2["paired_ml_vs_rule"]
        L += [f"## E2 panel {panel}. Simulator: {p2['label']}", "",
              f"Checkpoints {p2['checkpoints']}, check at 2.25 s, 5% false-alarm target. Never pooled with the other panel.", "",
              HEAD] + [mline(m) for m in p2["monitors"]] + ["",
              f"- **ML vs best rule, M2_rf - R5:** {100 * q['difference']:+.1f} points ({100 * q['ci'][0]:+.1f} to "
              f"{100 * q['ci'][1]:+.1f}), **{q['verdict']}**. ROC-AUC difference {p2['delong_ml_vs_rule']['difference']:+.3f} "
              f"(DeLong p = {p2['delong_ml_vs_rule']['p']:.3g}).",
              f"- Not reported: {p2['not_reported']}.", "", f"![E2 panel {panel}](e2_panel{panel}_curves.png)", ""]
    L += ["## E17. Share of the no-monitor cost removed (10 : 1 : 0.2)", "", "| Monitor | " +
          " | ".join(f"{int(r * 100)}% failures" for r in REF_RATES) + " |", "|---|" + "---|" * len(REF_RATES)]
    for name, t in (("real arm", real17), ("simulator panel A", sim17)):
        d = t["table"]
        d = d[(d.missed_failure == 10.0) & (d.tracking_request == 0.2)]
        for mon in d.monitor.unique():
            L.append(f"| {mon} ({name}) | " + " | ".join(
                f"{100 * d[(d.monitor == mon) & (d.failure_rate == r)].saving.iloc[0]:.0f}%" for r in REF_RATES) + " |")
    for name, t in (("Real arm", real17), ("Simulator panel A", sim17)):
        L += ["", f"{name}, ranking at 5% failures and tracking 0.2, by missed-failure weight: " +
              "; ".join(f"{w}: {' > '.join(r)}" for w, r in t["ranking"].items()) +
              f". **Robust over weights 5 to 20: {'yes' if t['robust'] else 'no, the ranking flips'}.**"]
    L += ["", "## E18. Deployment bar (300 attempts/h, 5% failures, 8-h shift; pass: >= 12 resets prevented per shift and "
          "<= 6 false alarms per hour)", "",
          "| Monitor | Saved share (E16) | Resets prevented per shift (95% CI) | False alarms per hour (95% CI) | Verdict |",
          "|---|---|---|---|---|"]
    L += [f"| {b['monitor']} | {b['saved_share']:.2f} | {b['resets_prevented_per_shift']:.1f} ({b['resets_ci'][0]:.1f} to "
          f"{b['resets_ci'][1]:.1f}) | {b['false_alarms_per_hour']:.1f} ({b['false_alarms_ci'][0]:.1f} to "
          f"{b['false_alarms_ci'][1]:.1f}) | **{b['verdict']}** |" for b in bars]
    L += ["", "Saved shares: " + "; ".join(b["saved_share_source"] for b in bars) + ".", "", "![E18](e18_bar.png)", ""]
    (out / "RESULT.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    m, r = e1["monitors"]
    b = bars[0]
    card = [f"## Lockbox result (Dec 1)" if opening else "## Lockbox result (Dec 1)  [DRY RUN: in-sample, NOT the result]",
            f"*Generated by `scripts/lockbox_run.py` ({res['run_on']}, commit `{res['git_commit'][:10]}`), unchanged.*", "",
            f"- **Data:** {', '.join(e1['policies'])}: {m['n']} attempts still running at 5 s ({m['n_failures']} failures)"
            + (", policies the model never saw." if opening else "."),
            f"- **Failures caught at 5 s:** {pct(m['detection'])} (95% CI {pct(m['detection_ci'][0])} to "
            f"{pct(m['detection_ci'][1])}), with {pct(m['false_alarm_rate'])} false alarms (target 10%; CI "
            f"{pct(m['false_alarm_ci'][0])} to {pct(m['false_alarm_ci'][1])}).",
            f"- **Against the best rule (R1, given the task):** R1 catches {pct(r['detection'])} at "
            f"{pct(r['false_alarm_rate'])} false alarms; difference {100 * e1['paired']['difference']:+.1f} points "
            f"({100 * e1['paired']['ci'][0]:+.1f} to {100 * e1['paired']['ci'][1]:+.1f}): {e1['paired']['verdict']}.",
            f"- **ROC-AUC:** {m['roc_auc']:.3f} (R1 {r['roc_auc']:.3f}).",
            f"- **Deployment bar (E18):** {b['resets_prevented_per_shift']:.1f} resets prevented per shift, "
            f"{b['false_alarms_per_hour']:.1f} false alarms per hour: **{b['verdict']}**.",
            f"- Full tables: `{out.relative_to(ROOT).as_posix()}/RESULT.md`."]
    (out / "model_card_block.md").write_text("\n".join(card) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
