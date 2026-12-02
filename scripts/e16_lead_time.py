"""E16 (analysis plan): is the warning early enough? Development data only, unseen-policy folds.

Question (E16): for caught failures, is the lead time (failure moment minus alarm time) at least the abort time?
Everything is fixed in the dated note under E16 in experiments/analysis_plan.md (Nov 28), written before this ran:
    Monitors   the selection memo's choices at the headline check, the only check the frozen monitors make.
               Can 2.25 s: cheap sensors R11 (deployed) vs M5_sequence (best ML); full sensors M2_rf (deployed) vs R5.
               Real arm 5 s: M3_gbt_grip vs R1. Alarm = score above the validation-fold threshold (Can 5%, real 10%).
    Failure    Can "lifted then dropped": first step after the can's highest point at which it is back within 2 cm of
    moment     its resting height or 8 cm below its highest point (task 01's rule). "Never lifted" and "lifted, not
               placed": the end of the attempt (7.5 s), an upper bound. Real arm: the attempt's end (upper bound).
    Abort time the median measured stop time from task 05 (--abort-time); until then 0.5, 1, 2, 3 and 4 s, provisional.
    Outcome    saved share = caught failures with lead >= abort time; saved x detection = share of all failures caught
               early enough (what E18 needs). Headline: dropped failures on Can. Bootstrap 95% intervals by attempt.

Writes reports/e16/: lead_times.csv (one row per caught failure), saved.csv, e16_lead_time.png, RESULT.md

Usage (project folder, virtual environment active):
    python scripts/e16_lead_time.py                       provisional: abort times 0.5, 1, 2, 3, 4 s
    python scripts/e16_lead_time.py --abort-time 1.8      with task 05's measured median stop time (seconds)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import task02_baselines as tb  # noqa: E402
import select_and_freeze as sf  # noqa: E402  (same prediction files and balance choice as the memo)

OUT = ROOT / "reports" / "e16"
HZ = 20
CAN_END_S = 150 / HZ
PROVISIONAL_ABORTS = [0.5, 1.0, 2.0, 3.0, 4.0]
SETUPS = [  # (dataset, tier, model, role)
    ("robomimic", "cheap", "R11", "deployed rule"),
    ("robomimic", "cheap", "M5_sequence", "best ML"),
    ("robomimic", "full", "M2_rf", "deployed ML"),
    ("robomimic", "full", "R5", "best rule"),
    ("armnetbench", "cheap", "M3_gbt_grip", "deployed ML"),
    ("armnetbench", "cheap", "R1", "best rule"),
]
NAMES = {"robomimic": "Simulator (Can)", "armnetbench": "Real arm"}


# ===================================================================== failure moments
def drop_step(can_z: np.ndarray, rest_z: float) -> int | None:
    """Task 01's 'lifted then dropped' rule, as a moment: first step after the peak back within 2 cm of rest or
    8 cm below the peak. None if the rule never fires (then the attempt is not a drop)."""
    peak = int(can_z.argmax())
    after = can_z[peak:]
    hit = np.flatnonzero((after < rest_z + 0.02) | (after < can_z.max() - 0.08))
    return peak + int(hit[0]) if len(hit) else None


def can_failure_moments(ids: list[str]) -> pd.Series:
    """Failure moment in seconds for every development Can failure (index = demo id)."""
    import h5py
    from clean_eda import find_can_slices

    meta = pd.read_csv(tb.PROC / "robomimic_attempts_clean.csv").set_index("demo")
    with h5py.File(tb.CAN_FILE, "r") as f:
        obj = np.stack([f["data"][d]["obs"]["object"][()] for d in ids]).astype(float)
    pos_sl, _, _ = find_can_slices(obj)
    can_z = obj[:, :, pos_sl][:, :, 2]
    # Task 01's resting height (median start height over every attempt), recovered exactly from its saved lift:
    # can_max_lift_m = highest point - resting height. Using only these failures' start heights could shift it.
    rest_z = float(np.median(can_z.max(axis=1) - meta.loc[ids, "can_max_lift_m"].to_numpy()))
    out = {}
    for i, d in enumerate(ids):
        ft = meta.loc[d, "failure_type_estimate"]
        if ft == "lifted then dropped":
            s = drop_step(can_z[i], rest_z)
            if s is None:
                raise ValueError(f"{d}: labelled 'lifted then dropped' but the drop rule never fires")
            out[d] = s / HZ
        else:
            out[d] = CAN_END_S
    return pd.Series(out, name="failure_s")


# ======================================================================== analysis
def boot(values: np.ndarray, rng, n=tb.N_BOOT) -> tuple[float, float]:
    if len(values) == 0:
        return np.nan, np.nan
    m = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def caught_failures(pred: pd.DataFrame, ds: str, tier: str, model: str) -> pd.DataFrame:
    head, key = tb.HEADLINE[ds], tb.primary_key(ds)
    d = pred[(pred.dataset == ds) & (pred.tier == tier) & (pred.model == model) & (pred.t == head)].copy()
    if d.empty:
        raise SystemExit(f"no predictions for {ds}/{tier}/{model} at t={head}")
    d["alarm"] = (d.score > d[f"thr_{key}"]).astype(int)
    d["alarm_s"] = head / HZ if ds == "robomimic" else float(head)
    return d[d.y == 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--abort-time", type=float, help="task 05's measured median stop time in seconds")
    ap.add_argument("--abort-note", default="", help="where the stop time comes from, printed in RESULT.md")
    a = ap.parse_args()
    aborts = [a.abort_time] if a.abort_time else PROVISIONAL_ABORTS
    provisional = a.abort_time is None
    rng = np.random.default_rng(tb.SEED)
    pred = sf.load_predictions()

    can_ids = sorted(set(pred[(pred.dataset == "robomimic") & (pred.y == 1)].id))
    moments = {"robomimic": can_failure_moments(can_ids)}
    real = pd.read_csv(tb.PROC / "armnetbench_episodes_clean.csv").set_index("episode_index")
    moments["armnetbench"] = real.duration_s.rename("failure_s")
    types = pd.read_csv(tb.PROC / "robomimic_attempts_clean.csv").set_index("demo").failure_type_estimate

    rows, saved = [], []
    for ds, tier, model, role in SETUPS:
        f = caught_failures(pred, ds, tier, model)
        f["failure_s"] = f.id.map(moments[ds]).astype(float)
        assert f.failure_s.notna().all(), f"{ds}/{model}: failures without a failure moment"
        f["ftype"] = f.id.map(types) if ds == "robomimic" else "real arm (attempt end)"
        f["lead_s"] = f.failure_s - f.alarm_s
        groups = {"all failures": f}
        if ds == "robomimic":
            groups.update({ft: f[f.ftype == ft] for ft in ["lifted then dropped", "never lifted", "lifted, not placed"]})
        for gname, g in groups.items():
            det = g.alarm.to_numpy()
            caught = g[g.alarm == 1]
            for ab in aborts:
                ok = (caught.lead_s >= ab).to_numpy(dtype=float)
                both = ((g.alarm == 1) & (g.lead_s >= ab)).to_numpy(dtype=float)
                lo, hi = boot(ok, rng)
                lo2, hi2 = boot(both, rng)
                saved.append({"dataset": ds, "tier": tier, "model": model, "role": role, "failures": gname,
                              "n_failures": len(g), "detection": det.mean() if len(det) else np.nan,
                              "n_caught": len(caught), "abort_s": ab,
                              "saved_share_of_caught": ok.mean() if len(ok) else np.nan, "ci_low": lo, "ci_high": hi,
                              "caught_early_enough_of_all": both.mean() if len(both) else np.nan,
                              "all_ci_low": lo2, "all_ci_high": hi2,
                              "upper_bound": gname != "lifted then dropped"})
        rows.append(f[f.alarm == 1].assign(model=model, role=role)[
            ["dataset", "tier", "model", "role", "id", "fold", "ftype", "alarm_s", "failure_s", "lead_s"]])

    OUT.mkdir(parents=True, exist_ok=True)
    lead = pd.concat(rows, ignore_index=True)
    sv = pd.DataFrame(saved)
    lead.to_csv(OUT / "lead_times.csv", index=False)
    sv.to_csv(OUT / "saved.csv", index=False)
    plot(lead, aborts)
    write_result(sv, lead, aborts, provisional, a.abort_note)
    print(f"wrote {OUT.relative_to(ROOT)}/ (RESULT.md, saved.csv, lead_times.csv, e16_lead_time.png)")
    h = sv[(sv.failures == "lifted then dropped")]
    for r in h.itertuples():
        print(f"  {r.tier:5s} {r.model:12s} abort {r.abort_s:g} s: dropped caught {r.n_caught}/{r.n_failures}, "
              f"saved {r.saved_share_of_caught:.0%} of caught, {r.caught_early_enough_of_all:.1%} of all drops")


def plot(lead: pd.DataFrame, aborts: list[float]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("robomimic", "cheap", "lifted then dropped"), ("robomimic", "full", "lifted then dropped"),
              ("armnetbench", "cheap", None)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (ds, tier, ft) in zip(axes, panels):
        for (model, role), g in lead[(lead.dataset == ds) & (lead.tier == tier)].groupby(["model", "role"]):
            if ft:
                g = g[g.ftype == ft]
            if g.empty:
                continue
            x = np.sort(g.lead_s.to_numpy())
            ax.step(x, 1 - np.arange(len(x)) / len(x), where="post", label=f"{model} ({role}, n={len(x)})")
        for ab in aborts:
            ax.axvline(ab, color="grey", ls=":", lw=0.8)
        ax.set_xlabel("lead time = failure moment - alarm (s)")
        ax.set_ylabel("share of caught failures with at least this lead")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{NAMES[ds]}, {tier}" + (f": {ft}" if ft else ": time to attempt end (upper bound)"), fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("E16: is the warning early enough? (development data; dotted lines = abort times)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "e16_lead_time.png", dpi=130)
    plt.close(fig)


def write_result(sv: pd.DataFrame, lead: pd.DataFrame, aborts: list[float], provisional: bool, note: str = "") -> None:
    pct = lambda v: "-" if pd.isna(v) else f"{100 * v:.0f}%"  # noqa: E731
    lines = ["# E16: is the warning early enough? (development data, unseen-policy folds)", ""]
    if provisional:
        lines += ["**PROVISIONAL: task 05's measured abort time is not in yet, so several abort times are shown. Rerun "
                  "with `--abort-time <median stop time>` for the result.**", ""]
    if note:
        lines += [f"**Stop time: {note}**", ""]
    lines += ["**Label caveat (task 06, Nov 28):** the 'lifted then dropped' type and its drop moment come from task 01's "
              "can-height rule. In the blind check of 30 watched replays only 4 of 10 automatic 'lifted then dropped' "
              "attempts were real drops: 4 were cans lowered while still held (or set on the divider) and 2 were tiny or "
              "ungripped lifts (reports/task06/label_check.md). So the dropped-can numbers below mix real drops with "
              "other failures, and the drop moment can be wrong for those. Because the labels failed the plan's gate (22 of 30, "
              "needed 27), the dropped-can numbers are **exploratory**: they cannot be recomputed on the watched sample (it "
              "has no verified drop moment), so they are kept as they are and no conclusion about drops is drawn from them. "
              "The primary E15 per-type analysis uses the watched sample only (reports/e15/RESULT.md).", ""]
    lines += ["Alarm at the headline check only (Can 2.25 s, real arm 5 s), as the frozen monitors do. Lead time = failure "
              "moment - alarm. Only 'lifted then dropped' has a real failure moment on Can; the other types and the "
              "real arm use the attempt's end, an upper bound. Dated plan note, Nov 28.", "",
              "## Headline: dropped cans (Can)", "",
              "| Sensors | Monitor | Abort time | Drops caught | Saved, of caught (95% CI) | Caught early enough, of all drops (95% CI) |",
              "|---|---|---|---|---|---|"]
    for r in sv[sv.failures == "lifted then dropped"].itertuples():
        lines.append(f"| {r.tier} | {r.model} ({r.role}) | {r.abort_s:g} s | {r.n_caught} of {r.n_failures} | "
                     f"{pct(r.saved_share_of_caught)} ({pct(r.ci_low)}-{pct(r.ci_high)}) | "
                     f"{pct(r.caught_early_enough_of_all)} ({pct(r.all_ci_low)}-{pct(r.all_ci_high)}) |")
    lines += ["", "Pre-registered reading: under 50% saved means alarms come too late to save most failures, and that is "
              "the headline limitation.", "", "## Every group (upper bounds marked)", "",
              tb.md_table(sv.assign(saved=sv.saved_share_of_caught.round(3),
                                    of_all=sv.caught_early_enough_of_all.round(3),
                                    detection=sv.detection.round(3))
                          [["dataset", "tier", "model", "failures", "abort_s", "n_failures", "detection", "n_caught",
                            "saved", "of_all", "upper_bound"]]),
              "", "## Lead times of caught failures (seconds)", "",
              tb.md_table(lead.groupby(["dataset", "tier", "model", "ftype"]).lead_s
                          .describe(percentiles=[0.1, 0.5, 0.9])[["count", "min", "10%", "50%", "90%", "max"]]
                          .round(2).reset_index()),
              "", "Plot: `e16_lead_time.png`. Lockbox not read."]
    (OUT / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
