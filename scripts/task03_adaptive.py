"""Task 03 (Christia): adaptive monitor and cost curves (analysis plan E12, E17, E7; Checklist 03).

The adaptive monitor starts from the cheap-sensor risk and asks for object tracking (the camera) only
for some attempts. Three ways to choose which attempts, compared at the same tracking budget:
    A5  cost-based gate: track where the expected cost saved by tracking is highest. The saving is
        estimated on validation folds: for each attempt, cost of the cheap-only decision minus cost of
        the full-sensor decision (10 per missed failure, 1 per false alarm, from configs/costs_and_bar.json),
        averaged within bins of the cheap risk. Its natural operating point tracks every attempt whose
        expected saving exceeds the tracking cost (0.2).
    A1  uncertainty band: track the attempts whose cheap risk is closest to the alarm threshold.
    A3  random requests (control), averaged over 20 random seeds.
For a tracked attempt the monitor uses the full-sensor risk, otherwise the cheap risk. Both risks are
calibrated (Platt or isotonic, chosen on validation folds), so they are on the same scale.

Everything is nested inside the unseen-checkpoint folds of task 02: models, calibration, gate, budget
cutoffs and the alarm threshold (5% false alarms) are all fitted on the training checkpoints only and
applied unchanged to the held-out checkpoint. Model parameters are read from task 02's run_info file for
the same fold when it exists, so both tasks use the same models; otherwise they are tuned here with the
same 30-trial budget.

Outputs in reports/task03/:
    curve_robomimic_t<t>.csv        detection, false alarms, tracking share and cost saving per method and budget
    paired_robomimic_t<t>.csv       full vs cheap, A5 vs full, A5 vs A3 at every budget (paired bootstrap)
    decision_robomimic_t<t>.md      the E12 decision table filled in, and the E17 cost sensitivity
    cost_curve_robomimic_t<t>.png   detection vs share of attempts tracked
    cost_saving_robomimic_t<t>.png  cost saved vs no monitor, at 5%, 10%, 20% failures
    learning_curve_robomimic.csv/.png   detection vs number of training checkpoints (E7)

Usage (project folder, virtual environment active; run task 02 on RoboMimic first so the models match):
    python scripts/task03_adaptive.py --quick          smoke test
    python scripts/task03_adaptive.py                  headline time (2.25 s)
    python scripts/task03_adaptive.py --times 15 30 45 60
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task02_baselines as T  # noqa: E402  (shared data loading, splits, features, models, calibration)

OUT = T.ROOT / "reports" / "task03"
CW = T.CFG["cost_weights"]
C_MISS, C_FA, C_TRACK = CW["missed_failure"], CW["false_alarm"], CW["tracking_request"]
GRID = T.CFG["sensitivity_grid"]
BUDGETS = np.round(np.linspace(0, 1, 11), 2)
N_RANDOM = 20
GATE_BINS = 10
FA = T.PRIMARY_FA["robomimic"]
MARGIN = 0.05      # "clearly beats" needs >= 5 points; "matches" = lower bound of (candidate - reference) >= -5 points


# ============================================================= models per fold
def task02_params(model: str, tier: str, t: int, test_group) -> tuple[dict | None, str | None]:
    f = T.OUT / "run_info_robomimic.json"
    if not f.exists():
        return None, None
    info = json.loads(f.read_text(encoding="utf-8"))
    bal = info["chosen_balance"].get(f"{tier}/{model}")
    for r in info["folds"]:
        if (r["tier"], r["t"], r["model"], r["balance"], r["test_group"]) == (tier, t, model, bal, str(test_group)):
            return r["params"], bal
    return None, bal


def cross_calibrated(s, y, g):
    """Calibrated validation risks: each validation group uses a calibrator fitted on the other groups."""
    method, cal_all = T.choose_calibrator(s, y, g)
    p = np.empty(len(s))
    for grp in np.unique(g):
        v = g == grp
        p[v] = cal_all(s[v]) if y[~v].min() == y[~v].max() else T.fit_calibrator(s[~v], y[~v], method)(s[v])
    return p, cal_all


def fold_risks(model, tier, t, test_grp, X, y, g, te, trials):
    params, bal = task02_params(model, tier, t, test_grp)
    if params is None:
        bal = bal or "none"
        params, *_ = T.tune(model, X[~te], y[~te], g[~te], bal, FA, trials)
    oof, ok = T.inner_oof(model, params, X[~te], y[~te], g[~te], bal)
    test_raw = T.fit(model, params, X[~te], y[~te], bal).predict_proba(X[te])[:, 1]
    return oof, ok, test_raw, params, bal


# ============================================================ monitor policies
def cost_of(alarm, y):
    return np.where(y == 1, np.where(alarm, 0.0, C_MISS), np.where(alarm, C_FA, 0.0))


class Gate:
    """A5: expected cost saved by tracking, as a function of the cheap risk (fitted on validation)."""

    def __init__(self, pc, pf, y, thr_c, thr_f):
        saving = cost_of(pc > thr_c, y) - cost_of(pf > thr_f, y)
        self.edges = np.unique(np.quantile(pc, np.linspace(0, 1, GATE_BINS + 1)[1:-1]))
        b = np.digitize(pc, self.edges)
        self.mean = np.array([saving[b == i].mean() if (b == i).any() else 0.0 for i in range(len(self.edges) + 1)])
        self.thr_c = thr_c

    def __call__(self, pc):
        # tiny tie-break toward the alarm threshold so equal-bin attempts are ordered sensibly
        return self.mean[np.digitize(pc, self.edges)] - 1e-6 * np.abs(pc - self.thr_c)


def tracked_mask(priority_val, priority, budget, rng=None):
    """Track attempts whose priority is above the validation cutoff for this budget."""
    if budget <= 0:
        return np.zeros(len(priority), bool)
    if budget >= 1:
        return np.ones(len(priority), bool)
    if rng is not None:                      # A3: random requests
        return rng.random(len(priority)) < budget
    return priority > np.quantile(priority_val, 1 - budget)


def run_fold(pc_v, pf_v, y_v, pc_t, pf_t, y_t, fold, ids):
    thr_c = T.threshold_at(pc_v, y_v, FA)
    thr_f = T.threshold_at(pf_v, y_v, FA)
    gate = Gate(pc_v, pf_v, y_v, thr_c, thr_f)
    prio = {"A5": (gate(pc_v), gate(pc_t)), "A1": (-np.abs(pc_v - thr_c), -np.abs(pc_t - thr_c))}
    rows, val_rows = [], []

    def record(method, budget, seed, tr_v, tr_t):
        comb_v, comb_t = np.where(tr_v, pf_v, pc_v), np.where(tr_t, pf_t, pc_t)
        thr = T.threshold_at(comb_v, y_v, FA)        # alarm threshold from validation only
        al_v = comb_v > thr
        val_rows.append({"fold": fold, "method": method, "budget": budget, "seed": seed,
                         "det": al_v[y_v == 1].mean(), "fa": al_v[y_v == 0].mean(), "track": tr_v.mean()})
        rows.append(pd.DataFrame({"id": ids, "fold": fold, "method": method, "budget": budget, "seed": seed,
                                  "y": y_t, "alarm": (comb_t > thr).astype(int), "tracked": tr_t.astype(int),
                                  "risk": comb_t}))

    none_v, none_t = np.zeros(len(y_v), bool), np.zeros(len(y_t), bool)
    record("cheap_only", 0.0, 0, none_v, none_t)
    record("full_only", 1.0, 0, ~none_v, ~none_t)
    for b in BUDGETS:
        for m in ("A5", "A1"):
            pv, pt = prio[m]
            record(m, b, 0, tracked_mask(pv, pv, b), tracked_mask(pv, pt, b))
        for seed in range(N_RANDOM):
            rv, rt = np.random.default_rng(T.SEED + seed), np.random.default_rng(10_000 + T.SEED + seed)
            record("A3", b, seed, tracked_mask(None, np.empty(len(y_v)), b, rv), tracked_mask(None, np.empty(len(y_t)), b, rt))
    natural = float((gate(pc_t) > C_TRACK).mean())
    natural_val = float((gate(pc_v) > C_TRACK).mean())
    return rows, val_rows, {"fold": fold, "a5_natural_share_test": natural, "a5_natural_share_val": natural_val,
                            "thr_cheap": thr_c, "thr_full": thr_f}


# ================================================================== summaries
def cost_saving(det, fa, track, failure_rate, c_miss=C_MISS, c_track=C_TRACK):
    """Share of the no-monitor cost removed (no monitor = every failure missed)."""
    cost = failure_rate * c_miss * (1 - det) + (1 - failure_rate) * C_FA * fa + c_track * track
    return 1 - cost / (failure_rate * c_miss)


def per_attempt(res: pd.DataFrame) -> pd.DataFrame:
    """One row per attempt, method and budget; A3 alarms averaged over seeds."""
    return res.groupby(["method", "budget", "id"], as_index=False).agg(y=("y", "first"), alarm=("alarm", "mean"),
                                                                        tracked=("tracked", "mean"))


def summarise_curve(pa: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for (m, b), d in pa.groupby(["method", "budget"]):
        y, a, tr = d.y.to_numpy(), d.alarm.to_numpy(), d.tracked.to_numpy()

        def det(i):
            return a[i][y[i] == 1].mean()

        lo, hi = T.boot_ci(det, len(y), rng)
        dd, fa, sh = det(np.arange(len(y))), a[y == 0].mean(), tr.mean()
        row = {"method": m, "budget": b, "tracking_share": sh, "detection": dd, "detection_ci_low": lo,
               "detection_ci_high": hi, "false_alarm_rate": fa, "false_alarms_per_hour": fa * T.SUCCESSES_PER_HOUR}
        for r in T.REF_FAILURE_RATES:
            row[f"cost_saving_{int(r * 100)}pct_failures"] = cost_saving(dd, fa, sh, r)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_diff(pa, a: tuple, b: tuple, rng) -> dict:
    wa = pa[(pa.method == a[0]) & (pa.budget == a[1])].set_index("id")
    wb = pa[(pa.method == b[0]) & (pa.budget == b[1])].set_index("id").reindex(wa.index)
    y, xa, xb = wa.y.to_numpy(), wa.alarm.to_numpy(), wb.alarm.to_numpy()

    def diff(i):
        f = y[i] == 1
        return xa[i][f].mean() - xb[i][f].mean()

    d0 = diff(np.arange(len(y)))
    lo, hi = T.boot_ci(diff, len(y), rng)
    return {"candidate": f"{a[0]}@{a[1]}", "reference": f"{b[0]}@{b[1]}", "difference": d0, "ci_low": lo,
            "ci_high": hi, "beats": lo > 0, "clearly_beats": lo > 0 and d0 >= MARGIN, "matches": lo >= -MARGIN}


def decision(paired: pd.DataFrame, a5_natural: float, budget_val_pick: float) -> list[str]:
    fc = paired[(paired.candidate == "full_only@1.0") & (paired.reference == "cheap_only@0.0")].iloc[0]
    a5 = paired[paired.candidate.str.startswith("A5@") & (paired.reference == "full_only@1.0")].copy()
    a5["budget"] = a5.candidate.str.split("@").str[1].astype(float)
    matching = a5[a5.matches].budget
    min_b = float(matching.min()) if len(matching) else None
    lines = ["| Check | Result |", "|---|---|",
             f"| Full sensors vs cheap only (detection difference, 95% CI) | {fc.difference:+.3f} ({fc.ci_low:+.3f} to {fc.ci_high:+.3f}): "
             f"{'clearly beats' if fc.clearly_beats else ('beats, not clearly' if fc.beats else 'does not beat')} |",
             f"| Smallest tracking budget where A5 matches full sensors | {'none' if min_b is None else f'{min_b:.0%}'} |",
             f"| A5 natural operating point (expected saving > tracking cost 0.2) | {a5_natural:.0%} of attempts tracked |",
             f"| A5 budget with the lowest validation cost (5% failures) | {budget_val_pick:.0%} |"]
    if not fc.clearly_beats:
        rec = "Cheap-only monitor: tracking is not worth its cost here (a valid finding)."
    elif min_b is not None and min_b <= 0.30:
        rec = "Adaptive monitor (main hypothesis)."
    elif min_b is None or min_b > 0.70:
        rec = "Always-on tracking, with its cost stated."
    else:
        rec = "Between 30% and 70% tracking: decide with the cost score (E17) at 10 : 1 : 0.2."
    lines += ["", f"**Recommendation from the E12 decision table (ML rows only):** {rec}",
              "", "Still needed before this is final: the rule rows (best rule, rule-based escalation R9) from Rasha, "
              "and E1/E2 on the lockbox (Dec 1)."]
    return lines


def plots(curve: pd.DataFrame, t: int, stub: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = " (STUB: pipeline check)" if stub else ""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, col in [("A5", "#1f77b4"), ("A1", "#ff7f0e"), ("A3", "#7f7f7f")]:
        d = curve[curve.method == m].sort_values("tracking_share")
        ax.plot(d.tracking_share, d.detection, marker="o", color=col, label=m)
        if m == "A5":
            ax.fill_between(d.tracking_share, d.detection_ci_low, d.detection_ci_high, color=col, alpha=0.15)
    for m, ls in [("cheap_only", ":"), ("full_only", "--")]:
        ax.axhline(curve[curve.method == m].detection.iloc[0], ls=ls, color="k", lw=1, label=m.replace("_", " "))
    ax.axvline(0.3, color="green", lw=0.6, alpha=0.6)
    ax.axvline(0.7, color="red", lw=0.6, alpha=0.6)
    ax.set_xlabel("share of attempts that request object tracking")
    ax.set_ylabel(f"failures caught at {FA:.0%} false alarms")
    ax.set_title(f"Adaptive monitor, unseen checkpoints, t = {t / T.CAN_HZ:.2f} s{tag}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"cost_curve_robomimic_t{t}.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    d = curve[curve.method == "A5"].sort_values("tracking_share")
    for r in T.REF_FAILURE_RATES:
        ax.plot(d.tracking_share, d[f"cost_saving_{int(r * 100)}pct_failures"], marker="o", label=f"{r:.0%} failures")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("share of attempts that request object tracking (A5)")
    ax.set_ylabel("share of the no-monitor cost removed")
    ax.set_title(f"Cost saving at 10 : 1 : 0.2, t = {t / T.CAN_HZ:.2f} s{tag}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"cost_saving_robomimic_t{t}.png", dpi=130)
    plt.close(fig)


# ============================================================ learning curve (E7)
def learning_curve(Xc, y, g, model, params, bal) -> pd.DataFrame:
    """Detection on each held-out checkpoint when training on k of the other development checkpoints."""
    rows = []
    groups = np.unique(g)
    for test_grp in groups:
        te = g == test_grp
        others = [x for x in groups if x != test_grp]
        for k in range(1, len(others) + 1):
            for combo in itertools.combinations(others, k):
                tr = np.isin(g, combo)
                if y[tr].min() == y[tr].max():
                    continue
                oof = np.zeros(tr.sum())
                skf = StratifiedKFold(5, shuffle=True, random_state=T.SEED)
                for a, b in skf.split(Xc[tr], y[tr]):     # threshold from training data only
                    oof[b] = T.fit(model, params, Xc[tr][a], y[tr][a], bal).predict_proba(Xc[tr][b])[:, 1]
                thr = T.threshold_at(oof, y[tr], FA)
                sc = T.fit(model, params, Xc[tr], y[tr], bal).predict_proba(Xc[te])[:, 1]
                rows.append({"test_checkpoint": test_grp, "n_training_checkpoints": k,
                             "training": "+".join(map(str, combo)), "detection": T.detection(sc, y[te], thr)})
    return pd.DataFrame(rows)


# ======================================================================== run
def run(times: list[int], model: str, trials: int, do_learning_curve: bool) -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    meta, arrays = T.load_can()
    split, split_mode = T.can_splits(meta)
    dev = (split == "dev").to_numpy()
    assert not meta.checkpoint[dev].isin(T.CAN_LOCKBOX).any(), "lockbox checkpoint in development data"
    rng = np.random.default_rng(T.SEED)
    for t in times:
        use = dev & (meta[f"done_by_step_{t}"].to_numpy() == 0)
        Xs, modes = {}, set()
        for tier in ("cheap", "full"):
            X_all, mode = T.features("robomimic", tier, t, arrays, meta.id)
            Xs[tier] = X_all[use]
            assert np.isfinite(Xs[tier]).all(), "Can attempts are all 150 steps; no feature row should be missing"
            modes.add(mode)
        y, g, ids = meta.y.to_numpy()[use], meta.group.to_numpy()[use], meta.id.to_numpy()[use]
        stub = split_mode == "stub" or "stub" in modes
        print(f"t={t}: {use.sum()} development attempts, splits = {split_mode}, features = {modes}, model = {model}")

        results, val_results, fold_info = [], [], []
        for test_grp in np.unique(g):
            te = g == test_grp
            r = {}
            for tier in ("cheap", "full"):
                r[tier] = fold_risks(model, tier, t, test_grp, Xs[tier], y, g, te, trials)
            ok = r["cheap"][1] & r["full"][1]
            y_v, g_v = y[~te][ok], g[~te][ok]
            pv, pt = {}, {}
            for tier in ("cheap", "full"):
                oof, _, test_raw, params, bal = r[tier]
                # One calibrator (fitted on the training checkpoints' out-of-fold scores) maps BOTH the validation
                # and the test scores. Fixed Nov 26: validation risks used to be cross-calibrated (each group by a
                # calibrator fitted on the others) while test risks used the all-groups calibrator, so thresholds
                # chosen on one scale were applied to another (cheap-only alarmed on 1.5% of successes, not 5%).
                # With one strictly increasing map, a threshold at 5% on validation equals task 02's raw-score threshold.
                _, cal = T.choose_calibrator(oof[ok], y_v, g_v)
                pv[tier], pt[tier] = cal(oof[ok]), cal(test_raw)
            rows, vrows, info = run_fold(pv["cheap"], pv["full"], y_v, pt["cheap"], pt["full"], y[te], str(test_grp), ids[te])
            info.update({"params_cheap": r["cheap"][3], "balance_cheap": r["cheap"][4],
                         "params_full": r["full"][3], "balance_full": r["full"][4]})
            results += rows
            val_results += vrows
            fold_info.append(info)
            print(f"  test checkpoint {test_grp}: done ({time.time() - t0:.0f} s)")

        res = pd.concat(results, ignore_index=True)
        pa = per_attempt(res)
        curve = summarise_curve(pa, rng)
        paired = [paired_diff(pa, ("full_only", 1.0), ("cheap_only", 0.0), rng)]
        for b in BUDGETS:
            paired.append(paired_diff(pa, ("A5", b), ("full_only", 1.0), rng))
            paired.append(paired_diff(pa, ("A5", b), ("A3", b), rng))
            paired.append(paired_diff(pa, ("A5", b), ("A1", b), rng))
        paired = pd.DataFrame(paired)

        # A5 budget chosen on validation folds (lowest cost at 5% failures), never on test results
        vr = pd.DataFrame(val_results)
        v5 = vr[vr.method == "A5"].groupby("budget")[["det", "fa", "track"]].mean()
        v5["cost"] = [1 - cost_saving(r.det, r.fa, r.track, 0.05) for r in v5.itertuples()]
        pick = float(v5.cost.idxmin())

        # E17 sensitivity: cost saving at 5% failures over the missed-failure and tracking weight grid
        sens = []
        for cm in GRID["missed_failure"]:
            for ct in GRID["tracking_request"]:
                for m, b in [("cheap_only", 0.0), ("full_only", 1.0), ("A5", pick)]:
                    c = curve[(curve.method == m) & (curve.budget == b)].iloc[0]
                    sens.append({"missed_failure_weight": cm, "tracking_weight": ct, "approach": f"{m}@{b}",
                                 "cost_saving_5pct_failures": cost_saving(c.detection, c.false_alarm_rate,
                                                                          c.tracking_share, 0.05, cm, ct)})
        sens = pd.DataFrame(sens)
        robust = sens[sens.tracking_weight == 0.2].pivot(index="missed_failure_weight", columns="approach",
                                                         values="cost_saving_5pct_failures")
        ranks = robust.loc[[w for w in GRID["robust_if_holds_for_missed_failure"] if w in robust.index]].idxmax(axis=1)

        # Consistency check against task 02: cheap-only and full-only are task 02's RF with its chosen balance, so
        # their realized false-alarm rate and detection should be close to task 02's (same folds, same thresholds).
        t2 = T.OUT / "comparison_robomimic.csv"
        if t2.exists():
            c2 = pd.read_csv(t2)
            c2 = c2[(c2.t == t) & (c2.model == "M2_rf") & (c2.chosen_balance.astype(str) == "True")]
            for tier, m in (("cheap", "cheap_only"), ("full", "full_only")):
                a, b = c2[c2.tier == tier], curve[curve.method == m]
                if len(a) and len(b):
                    a, b = a.iloc[0], b.iloc[0]
                    ok_ = abs(a.false_alarm_rate - b.false_alarm_rate) < 0.02 and abs(a.detection_fa05 - b.detection) < 0.05
                    print(f"  check vs task 02 ({tier}): false alarms {b.false_alarm_rate:.3f} vs {a.false_alarm_rate:.3f}, "
                          f"detection {b.detection:.3f} vs {a.detection_fa05:.3f} -> {'OK' if ok_ else 'MISMATCH, investigate'}")

        curve.to_csv(OUT / f"curve_robomimic_t{t}.csv", index=False)
        paired.to_csv(OUT / f"paired_robomimic_t{t}.csv", index=False)
        sens.to_csv(OUT / f"cost_sensitivity_robomimic_t{t}.csv", index=False)
        res.to_csv(OUT / f"attempts_robomimic_t{t}.csv", index=False)
        plots(curve, t, stub)
        a5_nat = float(np.mean([f["a5_natural_share_test"] for f in fold_info]))
        text = [f"# Task 03: adaptive monitor, RoboMimic, t = {t / T.CAN_HZ:.2f} s (step {t})\n",
                f"Splits: {split_mode}. Features: {sorted(modes)}. Model: {model}. Operating point: {FA:.0%} false alarms.",
                "Everything (models, calibration, gate, budget cutoffs, alarm threshold) is fitted on the training checkpoints "
                "of each fold and applied unchanged to the held-out checkpoint.\n"]
        if stub:
            text.append("**STUB RUN: pipeline check only, do not report these numbers.**\n")
        text += ["## Decision table (E12)\n", *decision(paired, a5_nat, pick),
                 "\n## Detection by method and tracking budget\n",
                 T.md_table(curve.sort_values(["method", "budget"]).round(3)),
                 "\n## Cost sensitivity (E17), 5% failures, tracking weight 0.2\n",
                 T.md_table(robust.round(3).reset_index()),
                 f"\nBest approach for missed-failure weights {GRID['robust_if_holds_for_missed_failure']}: "
                 f"{dict(ranks)}. Robust: {'yes' if ranks.nunique() == 1 else 'no, the ranking flips'}.\n",
                 f"Figures: cost_curve_robomimic_t{t}.png, cost_saving_robomimic_t{t}.png\n"]
        (OUT / f"decision_robomimic_t{t}.md").write_text("\n".join(text), encoding="utf-8")
        (OUT / f"run_info_robomimic_t{t}.json").write_text(json.dumps(
            {"split_mode": split_mode, "features": sorted(modes), "model": model, "a5_budget_chosen_on_validation": pick,
             "folds": fold_info, "minutes": round((time.time() - t0) / 60, 1)}, indent=2, default=str), encoding="utf-8")
        print(f"  -> {OUT / f'decision_robomimic_t{t}.md'}")

        if do_learning_curve and t == T.HEADLINE["robomimic"]:
            params, bal = fold_info[0]["params_cheap"], fold_info[0]["balance_cheap"]
            lc = learning_curve(Xs["cheap"], y, g, model, params, bal)
            lc.to_csv(OUT / "learning_curve_robomimic.csv", index=False)
            s = lc.groupby("n_training_checkpoints").detection.agg(["mean", "std", "count"])
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.errorbar(s.index, s["mean"], yerr=s["std"].fillna(0), marker="o", capsize=3)
            ax.set_xticks(s.index)
            ax.set_xlabel("number of training checkpoints")
            ax.set_ylabel(f"failures caught at {FA:.0%} false alarms (cheap tier)")
            ax.set_title(f"Learning curve over training policies{' (STUB)' if stub else ''}", fontsize=10)
            fig.tight_layout()
            fig.savefig(OUT / "learning_curve_robomimic.png", dpi=130)
            plt.close(fig)
            print(f"  learning curve -> {OUT / 'learning_curve_robomimic.png'}")
    print(f"Done in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--times", type=int, nargs="*", default=[T.HEADLINE["robomimic"]],
                    help="prediction steps (15, 30, 45, 60); default is the headline 45 = 2.25 s")
    ap.add_argument("--model", choices=["rf", "logreg"], default="rf",
                    help="model for both tiers; switch to the ladder winner once task 02 has real results")
    ap.add_argument("--trials", type=int, default=30, help="Optuna trials if task 02 parameters are missing")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 trials if tuning is needed, no learning curve")
    ap.add_argument("--no-learning-curve", action="store_true")
    a = ap.parse_args()
    run(a.times, a.model, 3 if a.quick else a.trials, not (a.quick or a.no_learning_curve))
