"""E6 (analysis plan): shortcut controls. Policy fingerprint, action ablation, progress-only model. Development data only.

Questions (E6): can a classifier tell which policy made an attempt from its first seconds? Does the monitor's
detection fall without action features, or with progress features only?

Three feature sets, all from the team feature module (features/build.py, columns "<channel>__<stat>"):
    all            every feature of the tier
    no actions     drops what the policy commands: Can "action*"; real arm "joint_cmd*" and "track_err*"
                   (tracking error = command - position, so it carries the command)
    progress only  where the arm (and can) is and how far it has moved: the "last" and "change" summaries of
                   position channels only. Can: eef_pos, gripper_qpos (+ can_pos, can_to_eef, can_to_eef_dist with
                   full sensors). Real arm: joint_pos.

Part 1, fingerprint. Multinomial logistic regression predicts the policy from the features, 5-fold stratified by
policy, 3 seeds. Balanced accuracy against chance (1 / number of development policies: 1/4 on Can, 1/5 on the real
arm; the plan's 1/13 and 1/7 count lockbox and unused policies, which E6 does not read).

Part 2, ablation. Logistic regression, leave-one-policy-out exactly like every other result: the threshold at the
operating point (Can 5%, real arm 10% false alarms) comes from inner leave-one-policy-out scores on the training
policies, then is applied unchanged to the held-out policy. Detection and false-alarm rate per feature set; the
differences (all minus each variant) use the paired bootstrap over attempts (shared definitions).

Choices the entry leaves open are fixed in the dated note under E6 in experiments/analysis_plan.md (Nov 27), written
before this script first ran: the feature sets above, logistic regression with fixed settings (C = 1, balanced class
weights, nothing tuned) as a fast stand-in for the monitor, headline times Can 2.25 s and real arm 5 s, and these cut-offs:
    fingerprint "well above chance"   lower 95% bound of balanced accuracy at least 2 x chance
    fingerprint "near chance"         upper 95% bound at most 1.5 x chance
    "large drop without actions"      all clearly beats no-actions (interval above 0 and at least 5 points)
    progress-only "matches"           shared definition: lower bound of (progress - all) no lower than -5 points
Optional: --with-rf repeats part 2 with a random forest of fixed settings (slower, about 15-25 min).

Writes reports/e6/: fingerprint.csv, ablation.csv, ablation_diff.csv, e6_shortcut_controls.png, RESULT.md

Usage (project folder, virtual environment active):
    python scripts/e6_shortcut_controls.py
    python scripts/e6_shortcut_controls.py --with-rf
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import task02_baselines as tb  # noqa: E402
from e5_random_split import load_meta, NAMES  # noqa: E402

OUT = ROOT / "reports" / "e6"
SEEDS = [tb.SEED, tb.SEED + 1, tb.SEED + 2]
DATASETS = {"robomimic": ["cheap", "full"], "armnetbench": ["cheap"]}
SETS = ["all", "no actions", "progress only"]
ACTION_RE = {"robomimic": r"^action\d", "armnetbench": r"^(joint_cmd|track_err)\d"}
PROGRESS_CH = {"robomimic": r"^(eef_pos|gripper_qpos|can_pos|can_to_eef)", "armnetbench": r"^joint_pos\d"}


# ===================================================================== features
def feature_frame(dataset: str, tier: str, steps: int, ids: pd.Series) -> pd.DataFrame:
    from features.build import build_features

    return build_features(dataset=dataset, tier=tier, prefix_steps=steps).reindex(ids.to_numpy())


def columns(dataset: str, cols: list[str], which: str) -> list[str]:
    if which == "all":
        return cols
    if which == "no actions":
        return [c for c in cols if not re.match(ACTION_RE[dataset], c)]
    return [c for c in cols if re.match(PROGRESS_CH[dataset], c) and c.split("__")[1] in ("last", "change")]


def make(model: str, multi: bool = False):
    if model == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=5000 if multi else 3000))
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                  class_weight="balanced", n_jobs=-1, random_state=tb.SEED)


# ================================================================== fingerprint
def fingerprint(X, g, rng) -> dict:
    labels = np.unique(g)
    accs, oof0 = [], None
    for seed in SEEDS:
        pred = np.empty(len(g), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, g):
            pred[te] = make("logreg", multi=True).fit(X[tr], g[tr]).predict(X[te])
        accs.append(balanced_accuracy_score(g, pred))
        oof0 = pred if oof0 is None else oof0
    boots = []
    for _ in range(tb.N_BOOT):
        i = rng.integers(0, len(g), len(g))
        if len(np.unique(g[i])) == len(labels):
            boots.append(balanced_accuracy_score(g[i], oof0[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"bal_acc": float(np.mean(accs)), "bal_acc_seed_min": min(accs), "bal_acc_seed_max": max(accs),
            "ci_low": float(lo), "ci_high": float(hi), "chance": 1 / len(labels), "n_policies": len(labels)}


def fp_verdict(r) -> str:
    if r.ci_low >= 2 * r.chance:
        return "well above chance"
    if r.ci_high <= 1.5 * r.chance:
        return "near chance"
    return "in between"


# ===================================================================== ablation
def inner_oof(model, X, y, g) -> np.ndarray:
    s = np.full(len(y), np.nan)
    for grp in np.unique(g):
        v = g == grp
        if y[~v].min() == y[~v].max():
            continue
        s[v] = make(model).fit(X[~v], y[~v]).predict_proba(X[v])[:, 1]
    return s


def lopo_alarms(model, X, y, g, fa) -> np.ndarray:
    """Alarm (0/1) for every attempt when its policy is held out; threshold from inner folds only."""
    alarm = np.full(len(y), -1)
    for grp in np.unique(g):
        te = g == grp
        oof = inner_oof(model, X[~te], y[~te], g[~te])
        ok = ~np.isnan(oof)
        thr = tb.threshold_at(oof[ok], y[~te][ok], fa)
        sc = make(model).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
        alarm[te] = (sc > thr).astype(int)
    return alarm


def paired_diff(y, a, b, rng) -> tuple[float, float, float]:
    """Detection(a) - detection(b) on the same failures, paired bootstrap over attempts."""
    f = np.flatnonzero(y == 1)
    d0 = a[f].mean() - b[f].mean()
    bs = [(lambda i: a[i].mean() - b[i].mean())(f[rng.integers(0, len(f), len(f))]) for _ in range(tb.N_BOOT)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d0), float(lo), float(hi)


def boot_rate(v, rng) -> tuple[float, float]:
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(tb.N_BOOT)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ========================================================================== run
def run_dataset(dataset: str, models: list[str], rng, t0) -> tuple[list, list, list]:
    meta, dev, times, info = load_meta(dataset)
    head, fa = tb.HEADLINE[dataset], tb.PRIMARY_FA[dataset]
    fp_rows, ab_rows, diff_rows = [], [], []
    for tier in DATASETS[dataset]:
        for t in times:
            df = feature_frame(dataset, tier, info["to_steps"][t], meta.id)
            use = dev & info["elig"][t] & np.isfinite(df.to_numpy(dtype=float)).all(1)
            y, g = meta.y.to_numpy()[use], meta.group.astype(str).to_numpy()[use]
            base = {"dataset": dataset, "tier": tier, "t": t, "headline": t == head, "n": int(use.sum())}
            alarms = {}
            for which in SETS:
                cols = columns(dataset, list(df.columns), which)
                X = df.loc[use, cols].to_numpy(dtype=float)
                fp = fingerprint(X, g, rng)
                fp_rows.append({**base, "features": which, "n_features": len(cols), **fp})
                for model in models:
                    a = lopo_alarms(model, X, y, g, fa)
                    alarms[(model, which)] = a
                    det, far = a[y == 1].mean(), a[y == 0].mean()
                    (dl, dh), (fl, fh) = boot_rate(a[y == 1], rng), boot_rate(a[y == 0], rng)
                    ab_rows.append({**base, "model": model, "features": which, "n_features": len(cols),
                                    "detection": det, "det_ci_low": dl, "det_ci_high": dh,
                                    "false_alarm_rate": far, "fa_ci_low": fl, "fa_ci_high": fh, "target_fa": fa})
                print(f"  {dataset:11s} {tier:5s} t={t:<3} {which:13s} fingerprint {fp['bal_acc']:.2f} "
                      f"(chance {fp['chance']:.2f})  detection " +
                      " ".join(f"{m} {alarms[(m, which)][y == 1].mean():.2f}" for m in models) +
                      f"  ({time.time() - t0:.0f} s)")
            for model in models:
                for which in SETS[1:]:
                    d, lo, hi = paired_diff(y, alarms[(model, "all")], alarms[(model, which)], rng)
                    diff_rows.append({**base, "model": model, "comparison": f"all - {which}",
                                      "diff": d, "ci_low": lo, "ci_high": hi})
    return fp_rows, ab_rows, diff_rows


def plot(fp: pd.DataFrame, ab: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(d, t) for d, tiers in DATASETS.items() for t in tiers]
    colors = {"all": "#1d4ed8", "no actions": "#c2410c", "progress only": "#15803d"}
    fig, axes = plt.subplots(2, len(panels), figsize=(4.2 * len(panels), 7), squeeze=False)
    for j, (ds, tier) in enumerate(panels):
        sec = (lambda x: x / tb.CAN_HZ) if ds == "robomimic" else (lambda x: x)
        f = fp[(fp.dataset == ds) & (fp.tier == tier)]
        a = ab[(ab.dataset == ds) & (ab.tier == tier) & (ab.model == "logreg")]
        for which, c in colors.items():
            ff, aa = f[f.features == which], a[a.features == which]
            axes[0][j].errorbar(sec(ff.t), ff.bal_acc, yerr=[ff.bal_acc - ff.ci_low, ff.ci_high - ff.bal_acc],
                                marker="o", color=c, capsize=3, label=which)
            axes[1][j].errorbar(sec(aa.t), aa.detection, yerr=[aa.detection - aa.det_ci_low, aa.det_ci_high - aa.detection],
                                marker="s", color=c, capsize=3, label=which)
        ch = f.chance.iloc[0]
        axes[0][j].axhline(ch, color="grey", ls="--", lw=0.8, label=f"chance ({ch:.2f})")
        axes[0][j].axhline(2 * ch, color="grey", ls=":", lw=0.8, label="2 x chance")
        axes[0][j].set_ylim(0, 1)
        axes[0][j].set_title(f"{NAMES[ds]}, {tier}: which policy?", fontsize=10)
        axes[0][j].set_ylabel("balanced accuracy")
        axes[1][j].set_ylim(0, 1)
        axes[1][j].set_title(f"detection at {int(tb.PRIMARY_FA[ds] * 100)}% false alarms (unseen policy)", fontsize=10)
        axes[1][j].set_ylabel("detection")
        axes[1][j].set_xlabel("prediction time (s)")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("E6: shortcut controls (logistic regression, development data)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "e6_shortcut_controls.png", dpi=130)
    plt.close(fig)


def write_result(fp: pd.DataFrame, ab: pd.DataFrame, diff: pd.DataFrame, models: list[str]) -> None:
    pct = lambda v: f"{100 * v:.1f}"  # noqa: E731
    lines = ["# E6: shortcut controls (development data only)", "",
             "Feature sets: all; no actions (commands removed); progress only (last and change of position channels).",
             "Fingerprint: multinomial logistic regression predicts the policy, 5-fold stratified, 3 seeds, balanced "
             "accuracy. Ablation: logistic regression (C = 1, balanced weights, nothing tuned), leave-one-policy-out, "
             "threshold from inner folds. Cut-offs from the dated plan note (Nov 27).", "", "## Headline", ""]
    lines += ["| Dataset | Sensors | Time | Features | Fingerprint (95% CI) | Chance | Fingerprint verdict | "
              "Detection (95% CI) | False alarms |", "|---|---|---|---|---|---|---|---|---|"]
    verdicts = {}
    for r in fp[fp.headline].itertuples():
        a = ab[ab.headline & (ab.dataset == r.dataset) & (ab.tier == r.tier) & (ab.features == r.features)
               & (ab.model == "logreg")].iloc[0]
        sec = f"{r.t / tb.CAN_HZ:.2f} s" if r.dataset == "robomimic" else f"{r.t} s"
        v = fp_verdict(r)
        verdicts[(r.dataset, r.tier, r.features)] = v
        lines.append(f"| {NAMES[r.dataset]} | {r.tier} | {sec} | {r.features} | {r.bal_acc:.2f} ({r.ci_low:.2f}-"
                     f"{r.ci_high:.2f}) | {r.chance:.2f} | {v} | {pct(a.detection)}% ({pct(a.det_ci_low)}-"
                     f"{pct(a.det_ci_high)}) | {pct(a.false_alarm_rate)}% |")
    lines += ["", "## Differences in detection (paired bootstrap, percentage points)", "",
              "| Dataset | Sensors | Model | Comparison | Difference (95% CI) | Reading |", "|---|---|---|---|---|---|"]
    concl = []
    for r in diff[diff.headline].itertuples():
        d, lo, hi = 100 * r.diff, 100 * r.ci_low, 100 * r.ci_high
        if r.comparison == "all - no actions":
            reading = ("large drop without actions" if (lo > 0 and d >= 5) else
                       "small drop without actions" + (" (detection rises without them)" if hi < 0 else ""))
        else:
            reading = ("progress only falls short" if hi > 5 else
                       "progress only matches all" + (" (and beats it)" if hi < 0 else ""))
        lines.append(f"| {NAMES[r.dataset]} | {r.tier} | {r.model} | {r.comparison} | {d:+.1f} ({lo:+.1f} to "
                     f"{hi:+.1f}) | {reading} |")
        if r.model == "logreg" and r.comparison == "all - no actions":
            fpv = verdicts[(r.dataset, r.tier, "all")]
            if fpv == "well above chance" and reading.startswith("large"):
                c = "the monitor partly recognises policies: leave-one-policy-out results are the honest ones, and the drop goes in the limitations"
            elif fpv == "near chance" and reading.startswith("small"):
                c = "the monitor reads behaviour, not identity"
            else:
                c = f"mixed (fingerprint {fpv}, {reading}): neither pre-written outcome holds; reported as is"
            concl.append(f"- {NAMES[r.dataset]}, {r.tier}: {c}.")
    lines += ["", "## Against the plan's outcomes (logistic regression, headline times)", ""] + concl
    lines += ["", "Fingerprinting is measured inside the development policies (a random split by design: the question is "
              "whether a policy can be recognised at all). Detection is always on an unseen policy.", "",
              "## Every prediction time (logistic regression)", "",
              tb.md_table(ab[ab.model == "logreg"].merge(
                  fp[["dataset", "tier", "t", "features", "bal_acc", "chance"]], on=["dataset", "tier", "t", "features"])
                  [["dataset", "tier", "t", "features", "n_features", "bal_acc", "chance", "detection", "false_alarm_rate"]]
                  .round(3)),
              "", "Plot: `e6_shortcut_controls.png`. Lockbox not read." +
              ("" if "rf" in models else " Random forest not run (use --with-rf).")]
    (OUT / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-rf", action="store_true", help="also run the ablation with a random forest (slower)")
    args = ap.parse_args()
    models = ["logreg", "rf"] if args.with_rf else ["logreg"]
    OUT.mkdir(parents=True, exist_ok=True)
    rng, t0 = np.random.default_rng(tb.SEED), time.time()
    rows = [run_dataset(d, models, rng, t0) for d in DATASETS]
    fp = pd.DataFrame([r for f, _, _ in rows for r in f])
    ab = pd.DataFrame([r for _, a, _ in rows for r in a])
    diff = pd.DataFrame([r for _, _, d in rows for r in d])
    fp.to_csv(OUT / "fingerprint.csv", index=False)
    ab.to_csv(OUT / "ablation.csv", index=False)
    diff.to_csv(OUT / "ablation_diff.csv", index=False)
    plot(fp, ab)
    write_result(fp, ab, diff, models)
    print(f"\nwrote {OUT.relative_to(ROOT)}/ (RESULT.md, fingerprint.csv, ablation.csv, ablation_diff.csv, plot)")
    print("\n".join(ln for ln in (OUT / "RESULT.md").read_text(encoding="utf-8").splitlines() if ln.startswith("- ")))


if __name__ == "__main__":
    main()
