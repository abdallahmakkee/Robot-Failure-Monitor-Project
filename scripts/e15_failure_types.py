"""E15, EXPLORATORY analysis (automatic labels): error analysis by failure type, simulator (RoboMimic Can), dev data.

Not the primary E15 result. The automatic failure types failed the plan's label gate (task 06: 22 of 30 agree, gate
27), so the primary per-type analysis is scripts/e15_watched_sample.py (watched sample, watched labels). This script
is kept unchanged in its numbers and reported as exploratory only.

Trains nothing: it reads the saved prediction files (reports/predictions/, shared format) and the failure types
estimated in task 01 (data/processed/robomimic_attempts_clean.csv, column failure_type_estimate, from the can's
height: never lifted / lifted then dropped / lifted, not placed). The lockbox is not read.

What it answers (E15):
    1. Which failure types does the monitor miss? Detection per type at the operating point (5% false alarms),
       per model and per prediction time, cheap and full sensors, with 95% bootstrap intervals.
    2. The prediction written down in advance: object state (full sensors) helps more for "lifted then dropped"
       than for "never lifted". For the same model with and without object state:
           gain(type) = detection(full) - detection(cheap) on that type's failures
           difference = gain(dropped) - gain(never lifted), paired bootstrap over attempts
       "Larger" uses the plan's shared definition of "beats": the 95% interval lies above 0. Headline: the
       random forest (the memo's choice with full sensors) at 2.25 s; LR and GBT are reported too.
    3. Case studies: the 5 most confident missed failures and the 5 most confident false alarms of the chosen
       full-sensor model at 2.25 s, with their risk at every prediction time (risk curves). The sensors behind
       each alarm are in scripts/e15_case_explanations.py (reports/e15/case_explanations.md).
Gate (E15): the automatic types are trusted only if the task 06 replay check (set up by Rasha, 30 clips watched
blind by Christia) agrees on at least 27 of 30. It agreed on 22 of 30, so the per-type numbers use the automatic labels.

Writes reports/e15/: detection_by_type.csv, prediction_test.csv, cases.csv, RESULT_exploratory_automatic_labels.md

Usage (project folder, virtual environment active):
    python scripts/e15_failure_types.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import task02_baselines as tb  # noqa: E402

DATASET, KEY = "robomimic", "fa05"
OUT = ROOT / "reports" / "e15"
TYPES = ["never lifted", "lifted then dropped", "lifted, not placed"]
MODELS = ["M1_logreg", "M2_rf", "M3_gbt"]
HEADLINE_MODEL = "M2_rf"
STEP_S = 1 / tb.CAN_HZ


def load() -> pd.DataFrame:
    run_info = json.loads((tb.OUT / f"run_info_{DATASET}.json").read_text(encoding="utf-8"))["chosen_balance"]
    parts = []
    for m in MODELS:
        f = tb.PRED_DIR / f"{DATASET}_{m}.csv"
        if not f.exists():
            print(f"  missing {f.name}, skipped")
            continue
        d = pd.read_csv(f)
        if "balance" in d and m in ("M1_logreg", "M2_rf"):        # task 02's balance chosen on validation folds
            short = {"M1_logreg": "logreg", "M2_rf": "rf"}[m]
            d = d[[run_info.get(f"{tier}/{short}") == b for tier, b in zip(d.tier, d.balance)]]
        parts.append(d)
    rule_files = [f for f in tb.PRED_DIR.glob(f"{DATASET}_*.csv") if f.stem.split("_")[1][:1] in tb.RULE_PREFIXES]
    rules = pd.concat([pd.read_csv(f) for f in rule_files], ignore_index=True) if rule_files else pd.DataFrame()
    if len(rules):                                                     # best rule per tier and time, validation only
        best = rules.groupby(["tier", "t", "model"]).val_detection.mean().reset_index()
        best = best.loc[best.groupby(["tier", "t"]).val_detection.idxmax(), ["tier", "t", "model"]]
        rules = rules.merge(best, on=["tier", "t", "model"]).assign(best_rule=True)
        parts.append(rules)
    p = pd.concat(parts, ignore_index=True)
    p["alarm"] = (p.score > p[f"thr_{KEY}"]).astype(int)
    types = pd.read_csv(ROOT / "data" / "processed" / f"{DATASET}_attempts_clean.csv")[["demo", "failure_type_estimate"]]
    p = p.merge(types.rename(columns={"demo": "id", "failure_type_estimate": "ftype"}), on="id", how="left")
    assert p.ftype.notna().all(), "attempts without a failure type"
    assert ((p.y == 1) == (p.ftype != "success")).all(), "failure type disagrees with the outcome label"
    return p


def boot(values: np.ndarray, rng, n=tb.N_BOOT) -> tuple[float, float]:
    if len(values) == 0:
        return np.nan, np.nan
    m = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def detection_by_type(p: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for (tier, t, model), d in p.groupby(["tier", "t", "model"]):
        label = f"best rule ({model})" if d.get("best_rule", pd.Series(False)).any() else model
        for ft in TYPES:
            a = d[d.ftype == ft].alarm.to_numpy()
            lo, hi = boot(a, rng)
            rows.append({"tier": tier, "t": t, "seconds": t * STEP_S, "model": label, "failure_type": ft,
                         "n_failures": len(a), "detection": a.mean() if len(a) else np.nan, "ci_low": lo, "ci_high": hi})
        s = d[d.y == 0].alarm.to_numpy()
        lo, hi = boot(s, rng)
        rows.append({"tier": tier, "t": t, "seconds": t * STEP_S, "model": label, "failure_type": "(false-alarm rate)",
                     "n_failures": len(s), "detection": s.mean() if len(s) else np.nan, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def prediction_test(p: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for t in sorted(p.t.unique()):
            d = p[(p.model == model) & (p.t == t) & p.ftype.isin(["never lifted", "lifted then dropped"])]
            w = d.pivot_table(index=["id", "ftype"], columns="tier", values="alarm").dropna().reset_index()
            if not {"cheap", "full"} <= set(w.columns) or w.empty:
                continue
            gain = (w["full"] - w["cheap"]).to_numpy()
            drop = (w.ftype == "lifted then dropped").to_numpy()

            def did(i):
                g, dr = gain[i], drop[i]
                return g[dr].mean() - g[~dr].mean() if dr.any() and (~dr).any() else np.nan

            d0 = did(np.arange(len(w)))
            bs = np.array([did(rng.integers(0, len(w), len(w))) for _ in range(tb.N_BOOT)])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            rows.append({"model": model, "t": t, "seconds": t * STEP_S,
                         "gain_dropped": gain[drop].mean(), "gain_never_lifted": gain[~drop].mean(),
                         "n_dropped": int(drop.sum()), "n_never_lifted": int((~drop).sum()),
                         "difference": d0, "ci_low": lo, "ci_high": hi,
                         "verdict": "confirmed" if lo > 0 else ("opposite" if hi < 0 else "not confirmed")})
    return pd.DataFrame(rows)


def cases(p: pd.DataFrame, head: int) -> pd.DataFrame:
    d = p[(p.model == HEADLINE_MODEL) & (p.tier == "full")]
    at = d[d.t == head]
    missed = at[(at.y == 1) & (at.alarm == 0)].nsmallest(5, "score").assign(case="missed failure (lowest score)")
    false_al = at[(at.y == 0) & (at.alarm == 1)].nlargest(5, "score").assign(case="false alarm (highest score)")
    pick = pd.concat([missed, false_al])[["case", "id", "fold", "ftype", "score", f"thr_{KEY}"]]
    curve = d[d.id.isin(pick.id)].pivot_table(index="id", columns="t", values="prob")
    curve.columns = [f"risk_at_{c * STEP_S:.2f}s" for c in curve.columns]
    return pick.merge(curve, left_on="id", right_index=True, how="left").rename(columns={"fold": "checkpoint"})


def main() -> None:
    rng = np.random.default_rng(tb.SEED)
    head = tb.HEADLINE[DATASET]
    p = load()
    OUT.mkdir(parents=True, exist_ok=True)
    det, pt, cs = detection_by_type(p, rng), prediction_test(p, rng), cases(p, head)
    det.to_csv(OUT / "detection_by_type.csv", index=False)
    pt.to_csv(OUT / "prediction_test.csv", index=False)
    cs.to_csv(OUT / "cases.csv", index=False)

    hd = det[det.t == head].pivot_table(index=["tier", "model"], columns="failure_type", values="detection").round(3)
    n = det[(det.t == head) & (det.model == HEADLINE_MODEL) & (det.tier == "full")].set_index("failure_type").n_failures
    pth = pt[pt.t == head]
    main_row = pth[pth.model == HEADLINE_MODEL]
    verdict = main_row.verdict.iloc[0] if len(main_row) else "not computed"
    (OUT / "RESULT_exploratory_automatic_labels.md").write_text(
        "# E15 (exploratory, automatic labels): error analysis by failure type (simulator, development data)\n\n"
        "**EXPLORATORY. Not the primary E15 result.** The failure types here are task 01's automatic estimates from "
        "the can's height. The plan trusts them for per-type results only if the task 06 replay check (set up by "
        "Rasha, 30 clips watched blind by Christia) agrees on at least 27 of 30. It agreed on 22 of 30 (only 4 of 10 "
        "automatic 'lifted then dropped' were real drops; `reports/task06/label_check.md`), so by the plan's fallback "
        "the primary analysis uses the watched sample only (`scripts/e15_watched_sample.py`, `RESULT.md`). The numbers "
        "below use the unverified automatic labels on all 569 development failures and are kept only as exploratory "
        "context; per-type conclusions should not be drawn from them.\n\n"
        f"Operating point: 5% false alarms, thresholds from validation folds only. Development attempts at "
        f"{head * STEP_S:.2f} s per type (full sensors): {n.drop('(false-alarm rate)', errors='ignore').to_dict()}.\n\n"
        f"## Detection per failure type at {head * STEP_S:.2f} s\n\n{tb.md_table(hd.reset_index())}\n\n"
        "Every time, with 95% intervals: `reports/e15/detection_by_type.csv`.\n\n"
        "## Prediction written in advance: object state helps more for 'lifted then dropped' than for 'never lifted'\n\n"
        "Gain = detection with full sensors minus cheap sensors, same model, same attempts. 'Confirmed' = the 95% "
        "interval of (gain on dropped - gain on never lifted) lies above 0 (the plan's definition of 'beats').\n\n"
        f"{tb.md_table(pt.round(3))}\n\n"
        f"**Headline ({HEADLINE_MODEL}, {head * STEP_S:.2f} s): {verdict}.**\n\n"
        f"## Case studies ({HEADLINE_MODEL}, full sensors, {head * STEP_S:.2f} s)\n\n"
        "The 5 most confident missed failures (lowest score) and the 5 most confident false alarms (highest score), "
        "with their calibrated risk at every prediction time.\n\n"
        f"{tb.md_table(cs.round(3))}\n\n"
        "The sensors behind each case: `reports/e15/case_explanations.md`.\n",
        encoding="utf-8")
    print(f"Headline prediction test ({HEADLINE_MODEL}, {head * STEP_S:.2f} s): {verdict}")
    print(f"Result (exploratory): {OUT / 'RESULT_exploratory_automatic_labels.md'}")


if __name__ == "__main__":
    main()
