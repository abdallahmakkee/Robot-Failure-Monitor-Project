"""Task 04 (Rasha): summary of M4 (one-class) and M5 (sequence) from the saved prediction files.

Reads reports/predictions/<dataset>_M4_oneclass.csv, _M5_sequence.csv, the rule files (R*, S1, T1) and, when
present, M1-M3 files. Writes reports/task04/summary_<dataset>.csv and reports/task04/summary.md:
    - every model per tier and time: validation detection, test detection and false alarms at the primary rate
      (Can 5%, real arm 10%), detection at 20%, ROC-AUC (mean over test folds);
    - paired bootstrap (1,000 resamples by attempt, seed from the config) of detection differences on the same
      attempts: M4 and M5 vs the best rule (chosen on validation detection), M5 vs M4, and M4/M5 vs M1-M3 if
      their files exist. "Beats" = 95% interval above 0 (analysis plan).
Development data only; the lockbox is untouched.

Usage: python scripts/task04_summary.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features import predictions  # noqa: E402

CFG = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))
SEED, N_BOOT = CFG["bootstrap"]["seed"], CFG["bootstrap"]["resamples"]
OUT = ROOT / "reports" / "task04"
PRIMARY = {"robomimic": "fa05", "armnetbench": "fa10"}
OURS = ["M4_oneclass", "M5_sequence"]


def auc(s, y):
    r = pd.Series(s).rank().to_numpy()
    p, n = (y == 1).sum(), (y == 0).sum()
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n) if p and n else np.nan


def load(ds):
    files = [f for f in predictions.PRED_DIR.glob(f"{ds}_*.csv")]
    keep = []
    for f in files:
        m = f.stem.split("_", 1)[1]
        if m[:1] in "RST" or m[:1] == "M":
            keep.append(predictions.read(f))
    df = pd.concat(keep, ignore_index=True)
    if "balance" in df and df.model.str.match(r"M[123]_").any():
        info = ROOT / "reports" / "task02" / f"run_info_{ds}.json"   # one balance option per M1/M2 (task 02)
        chosen = json.loads(info.read_text())["chosen_balance"] if info.exists() else {}
        names = {"logreg": "M1_logreg", "rf": "M2_rf"}
        ok = ~df.model.isin(names.values())
        for k, b in chosen.items():
            tier, m = k.split("/")
            ok |= (df.tier == tier) & (df.model == names[m]) & (df.balance == b)
        df = df[ok]
    return df


def table(df, key):
    rows = []
    for (tier, t, model), d in df.groupby(["tier", "t", "model"]):
        a = d.score > d[f"thr_{key}"]
        f, s = d.y == 1, d.y == 0
        rows.append({"tier": tier, "t": t, "model": model, "attempts": len(d),
                     "val_detection": d.groupby("fold").val_detection.first().mean() if "val_detection" in d
                     and d.val_detection.notna().any() else np.nan,
                     "test_detection": a[f].mean(), "test_false_alarms": a[s].mean(),
                     "test_detection_fa20": (d.score > d.thr_fa20)[f].mean(),
                     # mean over test folds: scores of different fold models are not on one scale
                     "roc_auc_fold_mean": np.nanmean([auc(x.score.to_numpy(), x.y.to_numpy())
                                                      for _, x in d.groupby("fold")])})
    return pd.DataFrame(rows)


def paired(d, a, b, key, rng):
    w = d[d.model.isin([a, b])].assign(alarm=lambda x: (x.score > x[f"thr_{key}"]).astype(int))
    w = w.pivot_table(index="id", columns="model", values="alarm").dropna()
    if not {a, b} <= set(w.columns):
        return None
    yy = d.drop_duplicates("id").set_index("id").y.reindex(w.index).to_numpy()
    xa, xb = w[a].to_numpy(), w[b].to_numpy()

    def diff(i):
        f = yy[i] == 1
        return xa[i][f].mean() - xb[i][f].mean() if f.any() else np.nan

    d0 = diff(np.arange(len(yy)))
    vals = [diff(rng.integers(0, len(yy), len(yy))) for _ in range(N_BOOT)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    verdict = f"{a} beats {b}" if lo > 0 else (f"{b} beats {a}" if hi < 0 else "no clear difference")
    if lo > 0 and d0 >= 0.05:
        verdict = f"{a} clearly beats {b}"
    return {"comparison": f"{a} - {b}", "difference": d0, "ci_low": lo, "ci_high": hi, "verdict": verdict}


def md(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    text = ["# Task 04: one-class (M4) and sequence (M5) models, development data only\n",
            "Detection at the primary false-alarm rate (Can 5%, real arm 10%) with thresholds from validation folds "
            "only. *Test* = the held-out checkpoint or policy inside the development data (lockbox untouched). The "
            "best rule is chosen per tier and time on validation detection. Differences are paired bootstraps on the "
            "same attempts (95% intervals).\n"]
    for ds, key in PRIMARY.items():
        df = load(ds)
        rng = np.random.default_rng(SEED)
        tab = table(df, key)
        tab.to_csv(OUT / f"summary_{ds}.csv", index=False, float_format="%.4f")
        rules = tab[tab.model.str[:1].isin(list("RST"))]
        best = rules.loc[rules.groupby(["tier", "t"]).val_detection.idxmax()].set_index(["tier", "t"]).model
        models = tab[tab.model.str.startswith("M")].copy()
        models["best_rule"] = [best.get((r.tier, r.t)) for r in models.itertuples()]
        cmp_rows = []
        for (tier, t), d in df.groupby(["tier", "t"]):
            br = best.get((tier, t))
            others = sorted(m for m in d.model.unique() if m.startswith("M") and m not in OURS)
            pairs = [(m, br) for m in OURS] + [("M5_sequence", "M4_oneclass")] + \
                    [(m, o) for m in OURS for o in others]
            for a, b in pairs:
                r = paired(d, a, b, key, rng) if b else None
                if r:
                    cmp_rows.append({"tier": tier, "t": t, **r})
        cmp = pd.DataFrame(cmp_rows)
        cmp.to_csv(OUT / f"comparisons_{ds}.csv", index=False, float_format="%.4f")
        text += [f"\n## {ds}: models\n", md(models.round(3)),
                 f"\n\n## {ds}: paired differences in detection at {key}\n", md(cmp.round(3)) if len(cmp) else "(none)"]
    for ds in PRIMARY:
        f = OUT / f"run_info_{ds}_M5.json"
        if f.exists():
            info = json.loads(f.read_text(encoding="utf-8"))
            ch = pd.DataFrame([{"tier": n["tier"], "t": n["t"], "arch": n["params"]["arch"],
                                "balance": n["params"]["balance"]} for n in info["folds"]])
            text += [f"\n\n## {ds}: M5 settings chosen (folds)\n",
                     md(ch.value_counts(["arch", "balance"]).rename("folds").reset_index())]
        f = OUT / f"run_info_{ds}_M4.json"
        if f.exists():
            info = json.loads(f.read_text(encoding="utf-8"))
            ch = pd.Series([n["params"]["method"] for n in info["folds"]]).value_counts()
            text += [f"\n\n## {ds}: M4 method chosen (folds)\n", md(ch.rename("folds").rename_axis("method").reset_index())]
    (OUT / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
