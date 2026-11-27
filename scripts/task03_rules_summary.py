"""Task 03 (Rasha): summary of every rule from the saved prediction files (experiment E11).

Reads reports/predictions/<dataset>_<rule>.csv and reports/predictions/rule_variants/, writes
    reports/rules/summary_<dataset>.csv   every rule, tier, time and version
    reports/rules/summary.md              best rule per time (chosen on validation detection only) and, on the
                                          real arm, the best rule with and without the task (E11)

Development data only (unseen-policy test folds inside the development set; the lockbox is untouched).
"Test" columns are the development test folds; the best rule is chosen on validation detection, never on them.

Usage: python scripts/task03_rules_summary.py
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

OUT = ROOT / "reports" / "rules"
PRIMARY = {"robomimic": "fa05", "armnetbench": "fa10"}
VARIANTS = {"": "main", "_notask": "notask", "_unseen_task": "unseen_task"}


def auc(score, y):
    pos, neg = y == 1, y == 0
    r = pd.Series(score).rank().to_numpy()
    return (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum())


def load() -> pd.DataFrame:
    files = [f for f in predictions.PRED_DIR.glob("*.csv") if f.stem.split("_", 1)[1][:1] in "RST"]
    files += sorted((predictions.PRED_DIR / "rule_variants").glob("*.csv"))
    df = pd.concat([predictions.read(f) for f in files], ignore_index=True)
    df["variant"] = "main"
    for suf, v in VARIANTS.items():
        if suf:
            m = df.model.str.endswith(suf)
            df.loc[m, "variant"] = v
            df.loc[m, "rule"] = df.loc[m, "model"].str[: -len(suf)]
    df["rule"] = df["rule"].fillna(df.model) if "rule" in df else df.model
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, variant, tier, t, rule), d in df.groupby(["dataset", "variant", "tier", "t", "rule"]):
        key = PRIMARY[ds]
        alarm = d.score > d[f"thr_{key}"]
        f, s = d.y == 1, d.y == 0
        rows.append({"dataset": ds, "variant": variant, "tier": tier, "t": t, "rule": rule, "attempts": len(d),
                     "val_detection": d.groupby("fold").val_detection.first().mean(),
                     "test_detection": alarm[f].mean(), "test_false_alarms": alarm[s].mean() if s.any() else np.nan,
                     "test_detection_fa20": (d.score > d.thr_fa20)[f].mean(),
                     "roc_auc": auc(d.score.to_numpy(), d.y.to_numpy()) if s.any() else np.nan})
    return pd.DataFrame(rows)


def flat(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p.columns = [f"{tier} t={t}" for tier, t in p.columns]
    return p.reset_index()


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main():
    df = load()
    table = summarise(df)
    OUT.mkdir(parents=True, exist_ok=True)
    text = ["# Rules: summary (task 03, development data only)\n",
            "Detection = share of failures with an alarm by the prediction time, at the primary false-alarm rate "
            "(Can 5%, real arm 10%), with thresholds from validation folds only. *Test* = the held-out checkpoint "
            "or policy inside the development data (the lockbox is untouched). The best rule is the one with the "
            "highest **validation** detection; its test-fold numbers are shown, not used to choose it.\n"]
    for ds, t_ in table.groupby("dataset"):
        t_.sort_values(["variant", "tier", "t", "val_detection"], ascending=[True, True, True, False]) \
          .to_csv(OUT / f"summary_{ds}.csv", index=False, float_format="%.4f")
        main_ = t_[t_.variant == "main"]
        best = main_.loc[main_.groupby(["tier", "t"]).val_detection.idxmax()]
        text += [f"\n## {ds}: best rule per tier and time\n",
                 md(best[["tier", "t", "rule", "val_detection", "test_detection", "test_false_alarms",
                          "test_detection_fa20", "roc_auc"]].reset_index(drop=True))]
        text += [f"\n\n### {ds}: every rule, validation detection (main version)\n",
                 md(flat(main_.pivot_table(index="rule", columns=["tier", "t"], values="val_detection").round(2)))]
        if ds == "armnetbench":
            e11 = []
            for v in ("main", "notask", "unseen_task"):
                d = t_[t_.variant == v]
                b = d.loc[d.groupby("t").val_detection.idxmax()]
                for _, r in b.iterrows():
                    e11.append({"version": v, "t": r.t, "best_rule": r.rule, "val_detection": r.val_detection,
                                "test_detection": r.test_detection, "test_false_alarms": r.test_false_alarms})
            text += ["\n\n## Real arm: best rule with the task (per-task thresholds), without it (one pooled "
                     "threshold), and on an unseen task (E19, leave one task out)\n", md(pd.DataFrame(e11))]
    info_f = OUT / "run_info_robomimic.json"
    if info_f.exists():
        info = json.loads(info_f.read_text(encoding="utf-8"))
        tr = [(r["t"], np.mean([f.get("tracking_share", np.nan) for f in r["folds"]]))
              for r in info["runs"] if r["rule"] == "R9"]
        if tr:
            text += ["\n\n## R9 escalation: share of attempts that request the object state\n",
                     md(pd.DataFrame(tr, columns=["t", "tracking_share"]))]
    (OUT / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
