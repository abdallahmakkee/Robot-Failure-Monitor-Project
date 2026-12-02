"""E15, primary analysis: failure types on the watched sample (task 06), simulator (RoboMimic Can), development data.

Why this script exists. The analysis plan's gate for E15 (reports/task06/label_check.md): the automatic failure types
(task 01, from the can's height) may be used for per-type results only if the blind replay check agrees on at least 27
of 30 clips; below that, "report per-type results only for the watched sample, and say so". The check agreed on 22 of
30, so this script applies that fallback:

    * the primary per-type analysis uses only the 30 watched attempts, with the watched (manual) labels;
    * scripts/e15_failure_types.py (all 569 development failures, automatic labels) is kept unchanged as an
      exploratory analysis (reports/e15/RESULT_exploratory_automatic_labels.md).

What it reads (nothing is trained, refitted or re-thresholded): the saved development predictions and their frozen
5%-false-alarm thresholds (reports/predictions/, via e15_failure_types.load), the watched labels
(reports/task06/label_check_results.csv) and the clip key (reports/task06/key/label_key.csv). The lockbox is not read:
every watched attempt is checked to be a development attempt in data/splits/robomimic_splits.csv.

Sampling design. The 30 clips were drawn 10 per AUTOMATIC type (task 06, seed 490), not at random from all failures.
So the unweighted numbers describe the 30 watched attempts only. A stratum-weighted estimate (each watched attempt
weighted by N_stratum / 10, where N_stratum is the number of development failures with its automatic type) is given as
an estimate for all development failures, with a stratified bootstrap interval; it rests on 10 attempts per stratum.

Writes reports/e15/: watched_detection_by_type.csv, watched_prediction_test.csv, RESULT.md

Usage (project folder, virtual environment active):
    python scripts/e15_watched_sample.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import math

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e15_failure_types as e15  # noqa: E402
import task02_baselines as tb  # noqa: E402

OUT = ROOT / "reports" / "e15"
LABELS = ROOT / "reports" / "task06" / "label_check_results.csv"
KEY = ROOT / "reports" / "task06" / "key" / "label_key.csv"
SPLITS = ROOT / "data" / "splits" / "robomimic_splits.csv"
GATE = 27                     # analysis plan / task 06: automatic types trusted only with >= 27 of 30 agreeing
N_CLIPS = 30
TYPES = e15.TYPES             # never lifted / lifted then dropped / lifted, not placed
STEP_S = e15.STEP_S
Z = 1.959963984540054


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson interval for k successes out of n (sensible for small n)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / den
    half = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def load_watched(labels: Path = LABELS, key: Path = KEY, splits: Path = SPLITS) -> pd.DataFrame:
    """The 30 watched attempts with their automatic and watched types, after checking the mapping and the split."""
    lab = pd.read_csv(labels)
    k = pd.read_csv(key)
    assert len(lab) == N_CLIPS and lab["clip"].is_unique, "expected 30 distinct clips"
    m = lab[["clip", "demo"]].merge(k[["clip", "demo"]], on="clip", how="outer", suffixes=("", "_key"), indicator=True)
    assert (m._merge == "both").all() and (m.demo == m.demo_key).all(), "clip -> demo mapping differs from the key"
    assert set(lab.watched_type) <= set(TYPES) | {"success", "unclear"}, "unknown watched type"
    sp = pd.read_csv(splits).set_index("demo")
    assert lab.demo.isin(sp.index).all(), "watched attempt missing from the splits file"
    assert (sp.loc[lab.demo, "split"] == "dev").all(), "a watched attempt is not a development attempt"
    return lab


def assert_development_only(p: pd.DataFrame, splits: Path = SPLITS) -> None:
    """Every prediction used here belongs to a development attempt; no lockbox attempt is read."""
    sp = pd.read_csv(splits)
    dev = set(sp.loc[sp.split == "dev", "demo"])
    assert set(p.id) <= dev, "a non-development attempt (lockbox or excluded) reached the E15 analysis"


def gate(lab: pd.DataFrame) -> dict:
    agree = int((lab.failure_type_estimate == lab.watched_type).sum())
    return {"agree": agree, "of": len(lab), "use_automatic_labels": agree >= GATE,
            "primary": "automatic labels, all development failures" if agree >= GATE
            else "watched sample only, watched labels"}


def weights(p: pd.DataFrame, lab: pd.DataFrame) -> pd.Series:
    """Per watched attempt: N (development failures with that automatic type) / n (watched with that automatic type)."""
    one = p[p.y == 1].drop_duplicates("id")
    big_n = one.ftype.value_counts()
    small_n = lab.failure_type_estimate.value_counts()
    return lab.set_index("demo").failure_type_estimate.map(lambda s: big_n[s] / small_n[s])


def _strat_boot(groups: list[np.ndarray], rng, n_boot: int) -> list[np.ndarray]:
    """Index sets resampled within each automatic stratum (the sampling design)."""
    return [np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(n_boot)]


def detection(p: pd.DataFrame, lab: pd.DataFrame, rng) -> pd.DataFrame:
    w = weights(p, lab)
    wl = lab.set_index("demo")
    rows = []
    for (tier, t, model), d in p.groupby(["tier", "t", "model"]):
        label = f"best rule ({model})" if d.get("best_rule", pd.Series(False)).any() else model
        q = d[d.id.isin(wl.index)].drop_duplicates("id").set_index("id").loc[wl.index]
        alarm = q.alarm.to_numpy()
        watched = wl.watched_type.to_numpy()
        auto = wl.failure_type_estimate.to_numpy()
        ww = w.loc[wl.index].to_numpy()
        groups = [np.flatnonzero(auto == s) for s in TYPES]
        boots = _strat_boot(groups, rng, tb.N_BOOT)
        for ft in TYPES:
            sel = watched == ft
            n, k = int(sel.sum()), int(alarm[sel].sum())
            lo, hi = wilson(k, n)

            def wrate(idx):
                s = idx[watched[idx] == ft]
                return np.nan if len(s) == 0 else float((ww[s] * alarm[s]).sum() / ww[s].sum())

            est = wrate(np.arange(len(alarm)))
            bs = np.array([wrate(b) for b in boots])
            wlo, whi = (np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(bs).any() else (np.nan, np.nan))
            rows.append({"tier": tier, "t": t, "seconds": t * STEP_S, "model": label, "watched_type": ft,
                         "n_watched": n, "caught": k, "detection_sample": k / n if n else np.nan,
                         "wilson_low": lo, "wilson_high": hi, "detection_weighted": est,
                         "weighted_low": wlo, "weighted_high": whi,
                         "unsure_labels": int(((wl.sure == "no").to_numpy() & sel).sum())})
    return pd.DataFrame(rows)


def prediction_test(p: pd.DataFrame, lab: pd.DataFrame, rng) -> pd.DataFrame:
    """The pre-registered E15 prediction on the watched sample: gain from object state (full - cheap, same model,
    same attempt) on watched drops minus on watched never-lifted. Paired; stratified bootstrap over attempts."""
    wl = lab.set_index("demo")
    rows = []
    for model in e15.MODELS:
        for t in sorted(p.t.unique()):
            d = p[(p.model == model) & (p.t == t) & p.id.isin(wl.index)]
            w = d.pivot_table(index="id", columns="tier", values="alarm").reindex(wl.index)
            if not {"cheap", "full"} <= set(w.columns) or w[["cheap", "full"]].isna().any().any():
                continue
            gain = (w["full"] - w["cheap"]).to_numpy()
            watched = wl.watched_type.to_numpy()
            auto = wl.failure_type_estimate.to_numpy()
            drop, never = watched == "lifted then dropped", watched == "never lifted"

            def did(idx):
                dr, nv = idx[drop[idx]], idx[never[idx]]
                return gain[dr].mean() - gain[nv].mean() if len(dr) and len(nv) else np.nan

            d0 = did(np.arange(len(gain)))
            groups = [np.flatnonzero(auto == s) for s in TYPES]
            bs = np.array([did(b) for b in _strat_boot(groups, rng, tb.N_BOOT)])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            rows.append({"model": model, "t": t, "seconds": t * STEP_S,
                         "n_dropped": int(drop.sum()), "n_never_lifted": int(never.sum()),
                         "gain_dropped": gain[drop].mean(), "gain_never_lifted": gain[never].mean(),
                         "difference": d0, "ci_low": lo, "ci_high": hi,
                         "verdict": "confirmed" if lo > 0 else ("opposite" if hi < 0 else "inconclusive")})
    return pd.DataFrame(rows)


def sampling_check(p: pd.DataFrame, lab: pd.DataFrame, head: int) -> dict:
    """In the stratum where automatic and watched labels agree (automatic 'never lifted', 10 of 10), compare the watched
    sample's detection with all development failures of that automatic type: a direct measure of sampling noise."""
    q = p[(p.model == e15.HEADLINE_MODEL) & (p.t == head) & (p.tier == "full") & (p.y == 1)]
    pop = q[q.ftype == "never lifted"]
    smp = pop[pop.id.isin(lab.demo)]
    k, n, rate = int(smp.alarm.sum()), len(smp), float(pop.alarm.mean())
    p_low = sum(math.comb(n, i) * rate ** i * (1 - rate) ** (n - i) for i in range(k + 1))
    return {"k": k, "n": n, "pop_rate": rate, "pop_n": len(pop), "p_at_most_k": p_low}


def _pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:.0f}%"


def main() -> None:
    rng = np.random.default_rng(tb.SEED)
    head = tb.HEADLINE[e15.DATASET]
    lab = load_watched()
    g = gate(lab)
    if g["use_automatic_labels"]:
        print(f"Agreement {g['agree']}/{g['of']} >= {GATE}: the automatic labels pass the gate; "
              "scripts/e15_failure_types.py is the primary analysis.")
        return
    p = e15.load()
    assert_development_only(p)
    det, pt = detection(p, lab, rng), prediction_test(p, lab, rng)
    sc = sampling_check(p, lab, head)
    OUT.mkdir(parents=True, exist_ok=True)
    det.to_csv(OUT / "watched_detection_by_type.csv", index=False)
    pt.to_csv(OUT / "watched_prediction_test.csv", index=False)

    counts = lab.watched_type.value_counts().reindex(TYPES, fill_value=0)
    conf = pd.crosstab(lab.failure_type_estimate, lab.watched_type).reindex(index=TYPES, columns=TYPES, fill_value=0)
    h = det[det.t == head]
    rf = h[(h.model == e15.HEADLINE_MODEL)].set_index(["tier", "watched_type"])
    rows = []
    for ft in TYPES:
        r = [ft, int(counts[ft])]
        for tier in ("cheap", "full"):
            x = rf.loc[(tier, ft)]
            r.append(f"{int(x.caught)}/{int(x.n_watched)} = {_pct(x.detection_sample)} "
                     f"({_pct(x.wilson_low)}-{_pct(x.wilson_high)})")
        x = rf.loc[("full", ft)]
        r.append(f"{_pct(x.detection_weighted)} ({_pct(x.weighted_low)}-{_pct(x.weighted_high)})")
        rows.append(r)
    t1 = pd.DataFrame(rows, columns=["watched type", "watched attempts", "RF cheap: caught (95% Wilson)",
                                     "RF full: caught (95% Wilson)", "RF full, weighted to all dev failures (95%)"])
    ph = pt[(pt.t == head) & (pt.model == e15.HEADLINE_MODEL)]
    verdict = ph.verdict.iloc[0] if len(ph) else "not computed"
    old = pd.read_csv(OUT / "prediction_test.csv")
    old = old[(old.t == head) & (old.model == e15.HEADLINE_MODEL)].iloc[0]
    new = ph.iloc[0]
    old_det = pd.read_csv(OUT / "detection_by_type.csv")
    old_det = old_det[(old_det.t == head) & (old_det.model == e15.HEADLINE_MODEL) & (old_det.tier == "full")]
    old_det = old_det.set_index("failure_type").detection
    ba = pd.DataFrame([
        ["Labels", "automatic (height rule), failed the gate", "watched (blind replay check)"],
        ["Attempts", "569 development failures (362 / 178 / 29 by automatic type)",
         f"30 watched failures ({int(counts['never lifted'])} / {int(counts['lifted then dropped'])} / "
         f"{int(counts['lifted, not placed'])} by watched type)"],
        ["RF full, 2.25 s: never lifted caught", _pct(old_det.get("never lifted")),
         _pct(rf.loc[("full", "never lifted")].detection_sample) + " of watched"],
        ["RF full, 2.25 s: lifted then dropped caught", _pct(old_det.get("lifted then dropped")),
         _pct(rf.loc[("full", "lifted then dropped")].detection_sample) + " of watched (n = "
         f"{int(counts['lifted then dropped'])})"],
        ["RF full, 2.25 s: lifted, not placed caught", _pct(old_det.get("lifted, not placed")),
         _pct(rf.loc[("full", "lifted, not placed")].detection_sample) + " of watched"],
        ["Prediction test (gain dropped - gain never lifted)",
         f"{100 * old.difference:+.1f} pts ({100 * old.ci_low:+.1f} to {100 * old.ci_high:+.1f}): {old.verdict}",
         f"{100 * new.difference:+.1f} pts ({100 * new.ci_low:+.1f} to {100 * new.ci_high:+.1f}), "
         f"n = {int(new.n_dropped)} drops / {int(new.n_never_lifted)} never lifted: {verdict}"],
        ["Status", "exploratory (labels failed the gate)", "primary (the plan's fallback); inconclusive"]],
        columns=["", "Before (automatic labels)", "After (watched sample)"])

    (OUT / "RESULT.md").write_text(
        "# E15: error analysis by failure type (simulator, development data only)\n\n"
        f"**Primary analysis: the watched sample.** The plan's gate (task 06): automatic failure types may be used for "
        f"per-type results only if the blind replay check agrees on at least {GATE} of {N_CLIPS}. It agreed on "
        f"{g['agree']} of {g['of']}, so per-type results below use only the {N_CLIPS} watched attempts and their "
        "watched labels (`reports/task06/label_check_results.csv`). The analysis on all 569 development failures with "
        "the automatic labels is kept, unchanged, as an exploratory analysis: "
        "`RESULT_exploratory_automatic_labels.md`.\n\n"
        "Nothing is retrained or re-thresholded: saved development predictions, frozen 5%-false-alarm thresholds from "
        "validation folds. Every watched attempt is a development attempt (checked against the splits file); the "
        "lockbox is not read.\n\n"
        "## The watched sample\n\n"
        "Drawn 10 per **automatic** type, not at random, so its type proportions and unweighted rates describe these "
        f"30 attempts only. {int((lab.sure == 'no').sum())} of the 30 watched labels are marked 'not sure'.\n\n"
        f"Automatic (rows) against watched (columns):\n\n{tb.md_table(conf.reset_index())}\n\n"
        f"## Detection by watched type, random forest at {head * STEP_S:.2f} s (5% false-alarm threshold)\n\n"
        f"{tb.md_table(t1)}\n\n"
        "The weighted column weights each watched attempt by (development failures of its automatic type) / 10, a "
        "stratified estimate for all development failures; with 10 attempts per stratum and only "
        f"{int(counts['lifted then dropped'])} watched drops its interval is wide and it is not a substitute for a "
        "larger watched sample. Every model, tier and time: `watched_detection_by_type.csv`.\n\n"
        f"**How noisy 10 per type is.** In the one stratum where the labels fully agree (automatic 'never lifted', "
        f"10 of 10 confirmed), the random forest with full sensors caught {sc['k']} of the {sc['n']} watched attempts, "
        f"against {_pct(sc['pop_rate'])} of all {sc['pop_n']} such development failures. Drawing {sc['k']} or fewer "
        f"by chance has probability {sc['p_at_most_k']:.3f}: the watched sample happened to contain hard never-lifted "
        "attempts (task 06 drew them uniformly at random within each automatic type). So per-type rates from this "
        "sample, weighted or not, are imprecise, and differences between types on it should not be read as real.\n\n"
        "## Prediction written in advance: object state helps more for drops than for never-lifted\n\n"
        "Same test as before (gain = full minus cheap detection, same model, same attempts; 'confirmed' if the 95% "
        "interval lies above 0, 'opposite' if below), on the watched labels, stratified bootstrap. "
        "'Inconclusive' when the interval spans 0.\n\n"
        f"{tb.md_table(pt.round(3))}\n\n"
        f"**Headline ({e15.HEADLINE_MODEL}, {head * STEP_S:.2f} s): {verdict}.** With "
        f"{int(counts['lifted then dropped'])} watched drops the test has very little power, so this neither confirms "
        "nor rejects the prediction.\n\n"
        "## Before and after\n\n"
        f"{tb.md_table(ba)}\n\n"
        "## Case studies\n\n"
        "The 10 case studies (`cases.csv`, `case_explanations.md`) are the most confident misses and false alarms on all "
        "development attempts. Their sensor explanations come from recorded states and stay valid. The 5 missed "
        "failures carry the automatic label 'lifted then dropped'; none of them is in the watched sample, so that "
        "label is unverified (the check confirmed 4 of 10 such labels as real drops).\n",
        encoding="utf-8")
    print(f"Gate: {g['agree']}/{g['of']} < {GATE} -> {g['primary']}")
    print(f"Headline prediction test on the watched sample ({e15.HEADLINE_MODEL}, {head * STEP_S:.2f} s): {verdict}")
    print(f"Result: {OUT / 'RESULT.md'}")


if __name__ == "__main__":
    main()
