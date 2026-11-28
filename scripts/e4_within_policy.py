"""E4 (analysis plan): within-policy upper bound. How much better is ML than the best rule inside one policy?

Everything is fixed in the dated note under E4 in experiments/analysis_plan.md (Nov 28), written before this ran:
    Data     development only: Can checkpoints 7, 9, 10, 12 (cheap and full), the 5 development real-arm policies.
    Within   gradient-boosted trees with task 07's chosen settings (reports/task07/run_info_*.json, "shap" entry),
             refit inside one checkpoint or policy: 5-fold stratified by outcome x 3 seeds, out-of-fold scores, no retuning.
    Rule     the best rule at each time (highest validation detection), its saved scores (a rule fits no weights).
    Unseen   the saved leave-one-policy-out scores of M3_gbt and the same rule, ROC-AUC inside each held-out policy.
    Test     per policy, gain = AUC(GBT) - AUC(rule); difference = within gain - unseen gain, averaged over policies,
             bootstrap over attempts inside each policy (1,000). "Much larger" = at least 0.05 with the 95% interval
             above 0; otherwise "similar". Headline: Can 2.25 s (cheap, full), real arm 5 s.

Writes reports/e4/: per_policy.csv, summary.csv, e4_within_policy.png, RESULT.md

Usage (project folder, virtual environment active):
    python scripts/e4_within_policy.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import task07_gbt  # noqa: E402,F401  (registers "gbt" in the task 02 pipeline)
import task02_baselines as tb  # noqa: E402
from e5_random_split import load_meta  # noqa: E402
import select_and_freeze as sf  # noqa: E402

OUT = ROOT / "reports" / "e4"
SEEDS = [tb.SEED, tb.SEED + 1, tb.SEED + 2]
LARGE = 0.05
DATASETS = {"robomimic": ["cheap", "full"], "armnetbench": ["cheap"]}
NAMES = {"robomimic": "Simulator (Can)", "armnetbench": "Real arm"}


def gbt_settings(dataset: str, tier: str) -> tuple[dict, str]:
    s = json.loads((tb.ROOT / "reports" / "task07" / f"run_info_{dataset}.json").read_text(encoding="utf-8"))["shap"][tier]
    return s["params"], s["balance"]


def auc(y, s) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def within_scores(X, y, params, bal, seed) -> np.ndarray:
    s = np.full(len(y), np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        s[te] = tb.fit("gbt", params, X[tr], y[tr], bal).predict_proba(X[te])[:, 1]
    return s


def best_rule(pred: pd.DataFrame, ds: str, tier: str, t) -> str:
    d = pred[(pred.dataset == ds) & (pred.tier == tier) & (pred.t == t) & pred.model.map(sf.is_rule)]
    return d.groupby("model").val_detection.mean().idxmax()


def run(ds: str, pred: pd.DataFrame, rng, t0) -> tuple[list, list]:
    meta, dev, times, info = load_meta(ds)
    head = tb.HEADLINE[ds]
    pol_rows, boot_rows = [], []
    for tier in DATASETS[ds]:
        params, bal = gbt_settings(ds, tier)
        for t in times:
            X_all, mode = tb.features(ds, tier, info["to_steps"][t], {}, meta.id)
            use = dev & info["elig"][t] & np.isfinite(X_all).all(1)
            X, y, g, ids = X_all[use], meta.y.to_numpy()[use], meta.group.astype(str).to_numpy()[use], meta.id.to_numpy()[use]
            rule = best_rule(pred, ds, tier, t)
            p = pred[(pred.dataset == ds) & (pred.tier == tier) & (pred.t == t)]
            rule_s = p[p.model == rule].drop_duplicates("id").set_index("id").score
            gbt_u = p[p.model == "M3_gbt"].drop_duplicates("id").set_index("id").score
            for grp in np.unique(g):
                m = g == grp
                Xg, yg, idg = X[m], y[m], ids[m]
                w = np.nanmean([within_scores(Xg, yg, params, bal, s) for s in SEEDS], axis=0)
                r, u = rule_s.reindex(idg).to_numpy(), gbt_u.reindex(idg).to_numpy()
                ok = ~(np.isnan(r) | np.isnan(u) | np.isnan(w))
                yo, wo, ro, uo = yg[ok], w[ok], r[ok], u[ok]
                gw, gu = auc(yo, wo) - auc(yo, ro), auc(yo, uo) - auc(yo, ro)
                bs = []
                for _ in range(tb.N_BOOT):
                    i = rng.integers(0, len(yo), len(yo))
                    if 0 < yo[i].sum() < len(i):
                        bs.append((auc(yo[i], wo[i]) - auc(yo[i], ro[i])) - (auc(yo[i], uo[i]) - auc(yo[i], ro[i])))
                pol_rows.append({"dataset": ds, "tier": tier, "t": t, "headline": t == head, "policy": grp,
                                 "n": int(ok.sum()), "failures": int(yo.sum()), "rule": rule,
                                 "auc_gbt_within": auc(yo, wo), "auc_gbt_unseen": auc(yo, uo), "auc_rule": auc(yo, ro),
                                 "gain_within": gw, "gain_unseen": gu, "difference": gw - gu})
                boot_rows.append({"dataset": ds, "tier": tier, "t": t, "policy": grp, "boots": np.array(bs)})
            print(f"  {ds:11s} {tier:5s} t={t:<3} rule {rule:4s} mean within gain "
                  f"{np.mean([r['gain_within'] for r in pol_rows[-len(np.unique(g)):]]):+.3f}, unseen gain "
                  f"{np.mean([r['gain_unseen'] for r in pol_rows[-len(np.unique(g)):]]):+.3f}  ({time.time() - t0:.0f} s)")
    return pol_rows, boot_rows


def summarise(pol: pd.DataFrame, boots: list) -> pd.DataFrame:
    rows = []
    for (ds, tier, t), d in pol.groupby(["dataset", "tier", "t"], sort=False):
        b = [x for x in boots if (x["dataset"], x["tier"], x["t"]) == (ds, tier, t)]
        k = min(len(x["boots"]) for x in b)
        mean_b = np.mean([x["boots"][:k] for x in b], axis=0)          # average over policies, per resample
        lo, hi = np.percentile(mean_b, [2.5, 97.5])
        diff = d.difference.mean()
        rows.append({"dataset": ds, "tier": tier, "t": t, "headline": bool(d.headline.iloc[0]), "rule": d.rule.iloc[0],
                     "gain_within": d.gain_within.mean(), "gain_unseen": d.gain_unseen.mean(), "difference": diff,
                     "ci_low": lo, "ci_high": hi, "n_policies": len(d),
                     "verdict": "much larger within policy" if (diff >= LARGE and lo > 0) else "similar"})
    return pd.DataFrame(rows)


def plot(pol: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(d, t) for d, tiers in DATASETS.items() for t in tiers]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.8), squeeze=False)
    for ax, (ds, tier) in zip(axes[0], panels):
        d = pol[(pol.dataset == ds) & (pol.tier == tier)]
        sec = (lambda x: x / tb.CAN_HZ) if ds == "robomimic" else (lambda x: x)
        for col, c, lab in [("auc_gbt_within", "#15803d", "GBT within policy"),
                            ("auc_gbt_unseen", "#1d4ed8", "GBT unseen policy"), ("auc_rule", "#c2410c", "best rule")]:
            m = d.groupby("t")[col].agg(["mean", "min", "max"])
            ax.plot(sec(m.index), m["mean"], marker="o", color=c, label=lab)
            ax.fill_between(sec(m.index), m["min"], m["max"], color=c, alpha=0.12, lw=0)
        ax.axhline(0.5, color="grey", ls="--", lw=0.8)
        ax.set_ylim(0.3, 1.0)
        ax.set_xlabel("prediction time (s)")
        ax.set_ylabel("ROC-AUC inside a policy")
        ax.set_title(f"{NAMES[ds]}, {tier} (band = range over policies)", fontsize=9)
    axes[0][0].legend(fontsize=7)
    fig.suptitle("E4: within-policy upper bound (development data)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "e4_within_policy.png", dpi=130)
    plt.close(fig)


def write_result(summ: pd.DataFrame, pol: pd.DataFrame) -> None:
    lines = ["# E4: within-policy upper bound (development data only)", "",
             "GBT refit inside each checkpoint or policy (5-fold x 3 seeds, task 07 settings) against the best rule; the "
             "unseen-policy gain uses the saved leave-one-policy-out scores on the same attempts. Gains are ROC-AUC "
             "differences inside a policy, averaged over policies. Dated plan note, Nov 28.", "", "## Headline", "",
             "| Dataset | Sensors | Time | Best rule | Gain within policy | Gain on an unseen policy | Difference (95% CI) | Verdict |",
             "|---|---|---|---|---|---|---|---|"]
    for r in summ[summ.headline].itertuples():
        sec = f"{r.t / tb.CAN_HZ:.2f} s" if r.dataset == "robomimic" else f"{r.t} s"
        lines.append(f"| {NAMES[r.dataset]} | {r.tier} | {sec} | {r.rule} | {r.gain_within:+.3f} | {r.gain_unseen:+.3f} | "
                     f"{r.difference:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f}) | {r.verdict} |")
    lines += ["", "Pre-registered outcomes: much larger within policy means a new policy costs most of the gain, so retrain "
              "per policy; similar means the monitor transfers.", "", "## Every time", "",
              tb.md_table(summ.drop(columns="headline").round(3)), "", "## Every policy", "",
              tb.md_table(pol.drop(columns="headline").round(3)), "", "Plot: `e4_within_policy.png`. Lockbox not read."]
    (OUT / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng, t0 = np.random.default_rng(tb.SEED), time.time()
    pred = sf.load_predictions()
    rows = [run(ds, pred, rng, t0) for ds in DATASETS]
    pol = pd.DataFrame([r for p, _ in rows for r in p])
    boots = [b for _, bs in rows for b in bs]
    summ = summarise(pol, boots)
    pol.to_csv(OUT / "per_policy.csv", index=False)
    summ.to_csv(OUT / "summary.csv", index=False)
    plot(pol)
    write_result(summ, pol)
    print(f"\nwrote {OUT.relative_to(ROOT)}/ (RESULT.md, per_policy.csv, summary.csv, e4_within_policy.png)")
    for r in summ[summ.headline].itertuples():
        print(f"  {r.dataset} {r.tier}: within {r.gain_within:+.3f}, unseen {r.gain_unseen:+.3f}, "
              f"difference {r.difference:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f}): {r.verdict}")


if __name__ == "__main__":
    main()
