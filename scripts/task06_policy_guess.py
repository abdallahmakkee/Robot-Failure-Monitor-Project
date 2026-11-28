"""Task 06 (Rasha): can a classifier guess which policy made an attempt from its first seconds? (shortcut check)

Christia's E6 (scripts/e6_shortcut_controls.py, reports/e6/) answers this with a multinomial logistic regression.
This script is an independent check, written separately, on the same rows and features:
    1. reproduce E6's logistic-regression number at every prediction time (same model settings: standardise, C = 1,
       balanced class weights; 5-fold stratified by policy; 3 seeds), so the team number is confirmed by other code;
    2. add a random forest (300 trees, min leaf 5, balanced; nothing tuned). A linear model can understate how
       recognisable a policy is, so the forest gives a second, non-linear answer.
Rows: development attempts still running at the prediction time (scripts/task03_rules.dev_prefix, the rows every
model and rule uses). Features: the shared summaries (features.build), cheap and full on the Can, cheap on the real
arm. Policy = checkpoint (Can: 7, 9, 10, 12) or policy (real arm: 5). Lockbox never read.
Balanced accuracy, mean over the 3 seeds, with a bootstrap 95% interval over attempts (first seed's predictions),
and E6's verdict cut-offs: "well above chance" = lower bound at least 2 x chance; "near chance" = upper bound at
most 1.5 x chance.

Writes reports/task06/policy_guess.csv and policy_guess.md.
Usage: python scripts/task06_policy_guess.py
"""
from __future__ import annotations

import json
import sys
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
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from features import build  # noqa: E402
from task03_rules import TIMES, dev_prefix  # noqa: E402

CFG = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))
SEED, N_BOOT = CFG["bootstrap"]["seed"], CFG["bootstrap"]["resamples"]
SEEDS = [SEED, SEED + 1, SEED + 2]
OUT = ROOT / "reports" / "task06"
SECONDS = {"robomimic": lambda t: t / 20, "armnetbench": lambda t: t}


def make(name: str):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                  class_weight="balanced", n_jobs=-1, random_state=SEED)


def guess(name: str, X: np.ndarray, g: np.ndarray, rng) -> dict:
    accs, first = [], None
    for seed in SEEDS:
        pred = np.empty(len(g), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, g):
            pred[te] = make(name).fit(X[tr], g[tr]).predict(X[te])
        accs.append(balanced_accuracy_score(g, pred))
        first = pred if first is None else first
    k = len(np.unique(g))
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(g), len(g))
        if len(np.unique(g[i])) == k:
            boots.append(balanced_accuracy_score(g[i], first[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    chance = 1 / k
    verdict = ("well above chance" if lo >= 2 * chance else "near chance" if hi <= 1.5 * chance else "in between")
    return {"balanced_accuracy": float(np.mean(accs)), "seed_min": min(accs), "seed_max": max(accs),
            "ci_low": float(lo), "ci_high": float(hi), "chance": chance, "policies": k, "verdict": verdict}


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for ds in ("robomimic", "armnetbench"):
        for tier in build.TIERS[ds]:
            for t in TIMES[ds]:
                P, y, folds = dev_prefix(ds, tier, t)
                g = folds["fold_unseen"].astype(str).to_numpy()
                X = P.summaries.to_numpy(dtype=float)
                for name in ("logreg", "rf"):
                    r = guess(name, X, g, rng)
                    rows.append({"dataset": ds, "tier": tier, "t": t, "seconds": SECONDS[ds](t), "attempts": len(g),
                                 "features": X.shape[1], "classifier": name, **r})
                    print(f"{ds:11s} {tier:5s} t={t:<3} {name:6s} {r['balanced_accuracy']:.3f} "
                          f"({r['ci_low']:.3f}-{r['ci_high']:.3f}), chance {r['chance']:.2f}: {r['verdict']}",
                          flush=True)
    df = pd.DataFrame(rows)
    # E6's saved numbers for the same rows, to show the independent reproduction agrees
    e6 = pd.read_csv(ROOT / "reports" / "e6" / "fingerprint.csv")
    e6 = e6[e6.features == "all"][["dataset", "tier", "t", "n", "bal_acc"]].rename(
        columns={"n": "e6_attempts", "bal_acc": "e6_logreg_balanced_accuracy"})
    df = df.merge(e6, on=["dataset", "tier", "t"], how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "policy_guess.csv", index=False, float_format="%.4f")
    lr = df[df.classifier == "logreg"]
    max_gap = float((lr.balanced_accuracy - lr.e6_logreg_balanced_accuracy).abs().max())
    same_rows = bool((lr.attempts == lr.e6_attempts).all())
    lines = ["# Task 06: can a classifier guess the policy from the first seconds? (development data)\n",
             "Balanced accuracy of guessing which policy made an attempt (Can: 4 development checkpoints, chance 0.25; "
             "real arm: 5 policies, chance 0.20), 5-fold stratified, mean of 3 seeds, 95% bootstrap interval. "
             "Same rows and features as the monitors.\n",
             f"Independent check of E6 (logistic regression): same number of attempts at every time: **{same_rows}**; largest "
             f"difference from E6's saved number: **{max_gap:.3f}**.\n",
             "| dataset | sensors | time | attempts | logistic regression (95% CI) | random forest (95% CI) | verdict (forest) |",
             "|---|---|---|---|---|---|---|"]
    for _, r in df[df.classifier == "rf"].iterrows():
        l_ = df[(df.classifier == "logreg") & (df.dataset == r.dataset) & (df.tier == r.tier) & (df.t == r.t)].iloc[0]
        lines.append(f"| {r.dataset} | {r.tier} | {r.seconds:g} s | {r.attempts} | {l_.balanced_accuracy:.2f} "
                     f"({l_.ci_low:.2f}-{l_.ci_high:.2f}) | {r.balanced_accuracy:.2f} ({r.ci_low:.2f}-{r.ci_high:.2f}) "
                     f"| {r.verdict} |")
    (OUT / "policy_guess.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
