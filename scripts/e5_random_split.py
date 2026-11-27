"""E5 (analysis plan): a random split, shown once on purpose, against leave-one-policy-out. Development data only.

Question (E5): how much does a random split overstate performance compared with leave-one-policy-out?
The same logistic regression, with the same fixed settings, is scored two ways on the same development attempts:
    random split           5-fold stratified (by outcome) cross-validation, 3 seeds. Every policy appears in training,
                           so the model can lean on recognising the policy.
    leave-one-policy-out   train on all development policies but one, score the one left out (simulator: checkpoints
                           7, 9, 10, 12; real arm: the 5 development policies). This is the protocol every other result uses.
Nothing is tuned in either arm (C = 1, class weights "balanced", scaling inside the training fold), so the only thing
that differs is the split. The lockbox is not read: only rows with split == "dev" are used.

Choices the plan entry leaves open are fixed in the dated note under E5 in experiments/analysis_plan.md (Nov 27),
written before this script was first run:
    - Lift is not in our data (its numbers in the plan are from the earlier exploration), so E5 runs on Can,
      cheap and full sensors; the real arm (cheap) is a secondary panel.
    - Headline: Can at 2.25 s and the real arm at 5 s. Other prediction times are shown in the plot.
    - Gap = pooled ROC-AUC under the random split minus pooled ROC-AUC under leave-one-policy-out, same attempts,
      paired DeLong test (the plan's shared rule for ROC-AUC differences), once per random-split seed.
    - "Large gap": at least 0.05 AUC with the 95% DeLong interval above 0, for all 3 seeds. Otherwise "small gap".
    - Also reported, not tested: ROC-AUC inside each held-out policy (the range the README quotes for Lift).

Writes reports/e5/: auc.csv (every dataset, tier, time, split), per_policy.csv, gap_test.csv, e5_random_split.png,
RESULT.md

Usage (project folder, virtual environment active):
    python scripts/e5_random_split.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import task02_baselines as tb  # noqa: E402

OUT = ROOT / "reports" / "e5"
SEEDS = [tb.SEED, tb.SEED + 1, tb.SEED + 2]
N_FOLDS = 5
LARGE_GAP = 0.05
DATASETS = {"robomimic": ["cheap", "full"], "armnetbench": ["cheap"]}
NAMES = {"robomimic": "Simulator (Can)", "armnetbench": "Real arm"}


# ========================================================================= data
def load_meta(dataset: str) -> tuple[pd.DataFrame, np.ndarray, list, dict]:
    """Attempt table, development mask, prediction times and the steps each time covers. No raw arrays are read:
    features come from the team module (features/build.py)."""
    if dataset == "robomimic":
        meta = pd.read_csv(tb.PROC / "robomimic_attempts_clean.csv").rename(columns={"demo": "id"})
        meta["group"] = meta.checkpoint
        split, mode = tb.can_splits(meta.assign(y=1 - meta.success))
        times = tb.CAN_STEPS
        elig = {s: meta[f"done_by_step_{s}"].to_numpy() == 0 for s in times}
        to_steps = {s: s for s in times}
    else:
        meta = pd.read_csv(tb.PROC / "armnetbench_episodes_clean.csv").rename(columns={"episode_index": "id"})
        meta["group"] = meta.policy_type
        split, mode = tb.real_splits(meta)
        times = tb.REAL_SECONDS
        elig = {s: meta[f"running_at_{s}s"].to_numpy() == 1 for s in times}
        to_steps = {s: s * tb.REAL_HZ for s in times}
    meta["y"] = 1 - meta.success
    dev = (split == "dev").to_numpy()
    if dataset == "robomimic":
        assert not meta.checkpoint[dev].isin(tb.CAN_LOCKBOX).any(), "lockbox checkpoint in development data"
    if mode != "team":
        print(f"  WARNING {dataset}: team split file not found, using the stub split ({mode})")
    return meta, dev, times, {"elig": elig, "to_steps": to_steps}


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))


# ======================================================================= splits
def random_split_scores(X, y, seed: int) -> np.ndarray:
    s = np.full(len(y), np.nan)
    for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(X, y):
        s[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return s


def lopo_scores(X, y, g) -> np.ndarray:
    s = np.full(len(y), np.nan)
    for grp in np.unique(g):
        te = g == grp
        if y[~te].min() == y[~te].max():
            continue
        s[te] = model().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return s


# ======================================================================= DeLong
def _midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x)


def delong_paired(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """Paired DeLong test of AUC(a) - AUC(b) on the same attempts (Sun and Xu's fast version)."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v10, v01 = [], [], []
    for s in (a, b):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.concatenate([s[pos], s[neg]]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[:m] - tx) / n)          # structural components, positives
        v01.append(1 - (tz[m:] - ty) / m)      # structural components, negatives
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    diff = aucs[0] - aucs[1]
    se = float(np.sqrt(max(var, 1e-12)))
    return {"auc_a": aucs[0], "auc_b": aucs[1], "diff": diff, "ci_low": diff - 1.96 * se,
            "ci_high": diff + 1.96 * se, "p": float(2 * stats.norm.sf(abs(diff) / se))}


def auc_or_nan(y, s) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


# ========================================================================== run
def run_dataset(dataset: str) -> tuple[list, list, list]:
    meta, dev, times, info = load_meta(dataset)
    head = tb.HEADLINE[dataset]
    auc_rows, pol_rows, gap_rows = [], [], []
    for tier in DATASETS[dataset]:
        for t in times:
            X_all, mode = tb.features(dataset, tier, info["to_steps"][t], {}, meta.id)
            use = dev & info["elig"][t] & np.isfinite(X_all).all(1)
            X, y, g = X_all[use], meta.y.to_numpy()[use], meta.group.to_numpy()[use]
            lo = lopo_scores(X, y, g)
            ok = ~np.isnan(lo)
            lopo_auc = auc_or_nan(y[ok], lo[ok])
            per_pol = {grp: auc_or_nan(y[ok & (g == grp)], lo[ok & (g == grp)]) for grp in np.unique(g)}
            base = {"dataset": dataset, "tier": tier, "t": t, "headline": t == head, "n": int(use.sum()),
                    "n_failures": int(y.sum()), "n_policies": len(np.unique(g)), "features": mode}
            auc_rows.append({**base, "split": "leave-one-policy-out", "seed": "", "auc": lopo_auc,
                             "per_policy_mean": np.nanmean(list(per_pol.values())),
                             "per_policy_min": np.nanmin(list(per_pol.values())),
                             "per_policy_max": np.nanmax(list(per_pol.values()))})
            for grp, a in per_pol.items():
                pol_rows.append({**base, "split": "leave-one-policy-out", "seed": "", "policy": grp, "auc": a,
                                 "n_policy": int((g == grp).sum()), "failure_rate": float(y[g == grp].mean())})
            for seed in SEEDS:
                rs = random_split_scores(X, y, seed)
                within = {grp: auc_or_nan(y[g == grp], rs[g == grp]) for grp in np.unique(g)}
                auc_rows.append({**base, "split": "random", "seed": seed, "auc": auc_or_nan(y, rs),
                                 "per_policy_mean": np.nanmean(list(within.values())),
                                 "per_policy_min": np.nanmin(list(within.values())),
                                 "per_policy_max": np.nanmax(list(within.values()))})
                for grp, a in within.items():
                    pol_rows.append({**base, "split": "random", "seed": seed, "policy": grp, "auc": a,
                                     "n_policy": int((g == grp).sum()), "failure_rate": float(y[g == grp].mean())})
                d = delong_paired(y[ok], rs[ok], lo[ok])
                gap_rows.append({**base, "seed": seed, "auc_random": d["auc_a"], "auc_lopo": d["auc_b"],
                                 "gap": d["diff"], "ci_low": d["ci_low"], "ci_high": d["ci_high"], "p": d["p"]})
            print(f"  {dataset:11s} {tier:5s} t={t:<3} n={use.sum():4d}  random "
                  f"{np.mean([r['auc_random'] for r in gap_rows[-len(SEEDS):]]):.3f}  "
                  f"leave-one-policy-out {lopo_auc:.3f}")
    return auc_rows, pol_rows, gap_rows


def verdict(rows: pd.DataFrame) -> str:
    large = (rows.gap >= LARGE_GAP) & (rows.ci_low > 0)
    return "large gap" if large.all() else "small gap"


def plot(auc: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(d, t) for d, tiers in DATASETS.items() for t in tiers if ((auc.dataset == d) & (auc.tier == t)).any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8), squeeze=False)
    for ax, (ds, tier) in zip(axes[0], panels):
        a = auc[(auc.dataset == ds) & (auc.tier == tier)]
        sec = a.t * (1 / tb.CAN_HZ) if ds == "robomimic" else a.t
        a = a.assign(sec=sec)
        r = a[a.split == "random"].groupby("sec").auc.agg(["mean", "min", "max"])
        lo = a[a.split == "leave-one-policy-out"].set_index("sec")
        ax.plot(r.index, r["mean"], marker="o", color="#c2410c", label="random split (3 seeds)")
        ax.fill_between(r.index, r["min"], r["max"], color="#c2410c", alpha=0.15, lw=0)
        ax.plot(lo.index, lo.auc, marker="s", color="#1d4ed8", label="leave-one-policy-out")
        ax.vlines(lo.index, lo.per_policy_min, lo.per_policy_max, color="#1d4ed8", alpha=0.35, lw=4,
                  label="range over held-out policies")
        ax.axhline(0.5, color="grey", ls="--", lw=0.8)
        ax.axvline(a.loc[a.headline, "sec"].iloc[0], color="grey", ls=":", lw=0.8)
        ax.set_ylim(0.2, 1.0)
        ax.set_xlabel("prediction time (s)")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(f"{NAMES[ds]}, {tier} sensors", fontsize=10)
    axes[0][0].legend(fontsize=7, loc="lower right")
    fig.suptitle("E5: random split vs leave-one-policy-out (logistic regression, development data)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "e5_random_split.png", dpi=130)
    plt.close(fig)


def write_result(auc: pd.DataFrame, pol: pd.DataFrame, gap: pd.DataFrame) -> None:
    head = gap[gap.headline]
    lines = ["# E5: random split vs leave-one-policy-out (development data only)", "",
             "Logistic regression, C = 1, balanced class weights, nothing tuned, so only the split differs.",
             "Random split: 5-fold stratified, 3 seeds. Leave-one-policy-out: the protocol every other result uses.",
             f"Gap = pooled ROC-AUC (random) minus pooled ROC-AUC (leave-one-policy-out), paired DeLong. "
             f"\"Large\" = at least {LARGE_GAP:.2f} with the 95% interval above 0 for all 3 seeds (dated plan note, Nov 27).",
             "", "## Headline", "",
             "| Dataset | Sensors | Time | Random AUC (3 seeds) | Leave-one-policy-out AUC | Held-out policies | "
             "Gap (95% CI, per seed) | Verdict |", "|---|---|---|---|---|---|---|---|"]
    for (ds, tier), h in head.groupby(["dataset", "tier"], sort=False):
        lo = auc[(auc.dataset == ds) & (auc.tier == tier) & auc.headline & (auc.split == "leave-one-policy-out")].iloc[0]
        t = h.t.iloc[0]
        sec = f"{t / tb.CAN_HZ:.2f} s" if ds == "robomimic" else f"{t} s"
        gaps = "; ".join(f"{r.gap:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f})" for r in h.itertuples())
        lines.append(f"| {NAMES[ds]} | {tier} | {sec} | {h.auc_random.min():.3f}-{h.auc_random.max():.3f} | "
                     f"{lo.auc:.3f} | {lo.per_policy_min:.2f}-{lo.per_policy_max:.2f} | {gaps} | {verdict(h)} |")
    lines += ["", "Pre-registered outcome (plan, E5): a large gap confirms why only unseen-policy splits are used; a "
              "small gap on Can means the policy shortcut is weaker there, which is reported with no change to the protocol.",
              "", "## Every prediction time", "", tb.md_table(
                  gap.groupby(["dataset", "tier", "t"], sort=False)
                  .agg(auc_random=("auc_random", "mean"), auc_lopo=("auc_lopo", "first"), gap_mean=("gap", "mean"),
                       gap_ci_low_min=("ci_low", "min"), n=("n", "first"))
                  .round(3).reset_index()),
              "", "## Inside each policy", "",
              "ROC-AUC computed inside one policy at a time removes the help a model gets from policies having different "
              "failure rates. If the random split's within-policy AUC is close to its pooled AUC, the gain is not only "
              "base-rate recognition.", "",
              tb.md_table(pol[pol.headline].groupby(["dataset", "tier", "policy", "split"], sort=False)
                          .agg(auc=("auc", "mean"), n=("n_policy", "first"), failure_rate=("failure_rate", "first"))
                          .round(3).reset_index()),
              "", "Plot: `e5_random_split.png`. Lockbox not read."]
    (OUT / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [run_dataset(d) for d in DATASETS]
    auc = pd.DataFrame([r for a, _, _ in rows for r in a])
    pol = pd.DataFrame([r for _, p, _ in rows for r in p])
    gap = pd.DataFrame([r for _, _, g in rows for r in g])
    auc.to_csv(OUT / "auc.csv", index=False)
    pol.to_csv(OUT / "per_policy.csv", index=False)
    gap.to_csv(OUT / "gap_test.csv", index=False)
    plot(auc)
    write_result(auc, pol, gap)
    print(f"\nwrote {OUT.relative_to(ROOT)}/ (RESULT.md, auc.csv, per_policy.csv, gap_test.csv, e5_random_split.png)")
    for (ds, tier), h in gap[gap.headline].groupby(["dataset", "tier"], sort=False):
        print(f"  {ds} {tier}: gap {h.gap.mean():+.3f}, {verdict(h)}")


if __name__ == "__main__":
    main()
