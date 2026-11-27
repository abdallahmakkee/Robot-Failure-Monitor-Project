"""E13 (analysis plan, test 3): does the monitor keep 90% of its clean detection with imperfect sensors?

Simulator (RoboMimic Can), development data only, 2.25 s, 5% false alarms. How it is run is fixed in the dated note
under E13 (Nov 27, written before this script ran):
    - Models: task 03's random forests with task 02's parameters (cheap and full sensors), trained on the CLEAN
      training checkpoints; calibration and every threshold from clean validation folds. Only the held-out
      checkpoint's inputs are corrupted, with Rasha's wrapper (evaluation/imperfect_sensors.py) and its frozen
      settings (configs/imperfect_sensors.json): the "realistic" setting and the one-factor-at-a-time sweep.
    - The object state is corrupted BEFORE features are built, then summarised exactly as the shared feature
      module does (features.build.summarise), so the features see only what a camera would give. Joint noise
      reaches the joint positions of both tiers.
    - Monitors: cheap-only (fallback), full-only (always-on tracking), A1 band and A5 gate at 10/30/50% tracking,
      and A5 at its validation-chosen budget from task 03 (0%: never uses the camera).
    - Clean reference: the same attempts through the wrapper with every fault at zero.
    - Missing frames: "hold" (headline; leading steps before the first frame filled with the first frame received)
      and "nan" (summaries over the available frames). No frame before T: that attempt uses the cheap risk.
    - Pass: detection with faults / clean detection >= 0.90 at "realistic" (paired bootstrap interval reported).

Writes reports/e13/: results.csv, RESULT.md, sweep_<fill>.png

Usage (project folder, virtual environment active; run after task 02 and task 03 so the parameters exist):
    python scripts/e13_imperfect_sensors.py --quick     smoke test: one held-out checkpoint, realistic only
    python scripts/e13_imperfect_sensors.py             full run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import task02_baselines as T  # noqa: E402
import task03_adaptive as A  # noqa: E402
from evaluation.imperfect_sensors import corrupt_attempt, corrupt_joints, load_settings, sweep_settings  # noqa: E402
from features.build import CAN_CHEAP, CAN_FULL, summarise  # noqa: E402

OUT = ROOT / "reports" / "e13"
MODEL = "rf"                                   # task 03's model
BUDGETS = (0.1, 0.3, 0.5)
HEADLINE = [("full_only", 1.0), ("A1", 0.1)]
PASS = 0.90
JOINT = slice(CAN_CHEAP.index("joint_pos0"), CAN_CHEAP.index("joint_pos6") + 1)
CAN_POS = slice(CAN_FULL.index("can_pos0"), CAN_FULL.index("can_pos2") + 1)
REL = slice(CAN_FULL.index("can_to_eef0"), CAN_FULL.index("can_to_eef2") + 1)
DIST = CAN_FULL.index("can_to_eef_dist")


def load_raw_poses(ids, steps: int) -> dict:
    """Clean object state and gripper pose (first `steps` steps) of the given attempts, for the wrapper."""
    import h5py

    out = {"obj": [], "eef_pos": [], "eef_quat": []}
    with h5py.File(T.CAN_FILE, "r") as f:
        for d in ids:
            o = f["data"][d]["obs"]
            out["obj"].append(o["object"][:steps])
            out["eef_pos"].append(o["robot0_eef_pos"][:steps])
            out["eef_quat"].append(o["robot0_eef_quat"][:steps])
    return {k: np.stack(v).astype(float) for k, v in out.items()}


def nan_summarise(X: np.ndarray, channels: list[str]) -> pd.DataFrame:
    """summarise() over the available steps only (fill="nan" mode)."""
    first = np.argmax(~np.isnan(X), axis=1)
    last = X.shape[1] - 1 - np.argmax(~np.isnan(X[:, ::-1]), axis=1)
    n, _, c = X.shape
    r = np.arange(n)[:, None]
    cc = np.arange(c)[None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)               # all-NaN channels stay NaN (fallback)
        parts = {"last": X[r, last, cc], "mean": np.nanmean(X, 1), "std": np.nanstd(X, 1), "min": np.nanmin(X, 1),
                 "max": np.nanmax(X, 1), "change": X[r, last, cc] - X[r, first, cc]}
    return pd.DataFrame({f"{ch}__{st}": parts[st][:, j] for st in ("last", "mean", "std", "min", "max", "change")
                         for j, ch in enumerate(channels)})


def corrupted_features(full_clean: np.ndarray, raw: dict, ids, faults, fill: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cheap and full feature matrices of the corrupted attempts, and which attempts have no camera frame at all."""
    X = full_clean.copy()                                             # n x T x 33, clean channels
    for i, a in enumerate(ids):
        X[i, :, JOINT] = corrupt_joints(X[i, :, JOINT], faults, a)
        r = corrupt_attempt(raw["obj"][i], raw["eef_pos"][i], raw["eef_quat"][i], faults, a, fill="nan" if fill == "nan" else "hold")
        obj = r["obj"]
        X[i, :, CAN_POS] = obj[:, 7:10]
        rel = obj[:, 0:3].copy()
        if fill == "hold":                                            # leading gap: the first frame received (known by T)
            for part in (X[i, :, CAN_POS], rel):
                ok = ~np.isnan(part[:, 0])
                if ok.any():
                    part[: np.argmax(ok)] = part[np.argmax(ok)]
        else:
            rel[0] = rel[1] if np.isnan(rel[0]).all() else rel[0]     # team rule: step 0 copies step 1
        X[i, :, REL] = rel
        X[i, :, DIST] = np.linalg.norm(rel, axis=1)
    no_frame = np.isnan(X[:, :, CAN_POS]).all(axis=(1, 2)) | np.isnan(X[:, :, REL]).all(axis=(1, 2))
    summ = nan_summarise if fill == "nan" else summarise
    cheap = summ(X[:, :, : len(CAN_CHEAP)], CAN_CHEAP).to_numpy(float)
    if fill == "hold":
        X = np.where(np.isnan(X), 0.0, X)                             # only attempts with no frame at all; they fall back
    full = summ(X, CAN_FULL).to_numpy(float)
    return cheap, full, no_frame | ~np.isfinite(full).all(1)


def decisions(pv: dict, y_v, pt: dict, gate) -> dict:
    """Alarm decisions of every monitor on the test attempts; thresholds and cutoffs from validation only."""
    thr_c = T.threshold_at(pv["cheap"], y_v, A.FA)
    prio = {"A5": (gate(pv["cheap"]), gate(pt["cheap"])),
            "A1": (-np.abs(pv["cheap"] - thr_c), -np.abs(pt["cheap"] - thr_c))}
    out = {}

    def add(name, b, tr_v, tr_t):
        comb_v, comb_t = np.where(tr_v, pv["full"], pv["cheap"]), np.where(tr_t, pt["full"], pt["cheap"])
        thr = T.threshold_at(comb_v, y_v, A.FA)
        out[(name, b)] = (comb_t > thr, tr_t)

    n_v, n_t = len(y_v), len(pt["cheap"])
    add("cheap_only", 0.0, np.zeros(n_v, bool), np.zeros(n_t, bool))
    add("full_only", 1.0, np.ones(n_v, bool), np.ones(n_t, bool))
    for b in BUDGETS:
        for m in ("A1", "A5"):
            pvv, ptt = prio[m]
            add(m, b, A.tracked_mask(pvv, pvv, b), A.tracked_mask(pvv, ptt, b))
    return out


def run(fills: list[str], quick: bool) -> None:
    t0 = time.time()
    t = T.HEADLINE["robomimic"]
    meta, arrays = T.load_can()
    split, mode = T.can_splits(meta)
    if mode != "team":
        sys.exit("E13 needs the frozen team splits.")
    use = ((split == "dev") & (meta[f"done_by_step_{t}"] == 0)).to_numpy()
    y, g, ids = meta.y.to_numpy()[use], meta.group.to_numpy()[use], meta.id.to_numpy()[use]
    Xs = {tier: T.features("robomimic", tier, t, arrays, meta.id)[0][use] for tier in ("cheap", "full")}
    full_clean = arrays["full"][use, :t]
    # the summaries built here must equal the shared module's features, or the comparison is not like for like
    assert np.allclose(summarise(full_clean, CAN_FULL).to_numpy(float), Xs["full"], atol=1e-9), "feature mismatch"
    raw = load_raw_poses(ids, t)
    a5_pick = json.loads((A.OUT / f"run_info_robomimic_t{t}.json").read_text(encoding="utf-8"))["a5_budget_chosen_on_validation"]

    settings = [("clean", "-", 0.0, load_settings("clean")), ("realistic", "-", 0.0, load_settings("realistic"))]
    if not quick:
        settings += [("sweep", f, v, s) for f, v, s in sweep_settings()]
    print(f"E13: {use.sum()} development attempts at t={t}, {len(settings)} settings, fill = {fills}")

    rows = []
    groups = np.unique(g)[:1] if quick else np.unique(g)
    for test_grp in groups:
        te = g == test_grp
        models, pv = {}, {}
        for tier in ("cheap", "full"):
            params, bal = A.task02_params(MODEL, tier, t, test_grp)
            if params is None:
                sys.exit(f"task 02 parameters missing for {tier}, checkpoint {test_grp}: run task 02 first")
            oof, ok = T.inner_oof(MODEL, params, Xs[tier][~te], y[~te], g[~te], bal)
            models[tier] = (T.fit(MODEL, params, Xs[tier][~te], y[~te], bal), oof, ok)
        ok = models["cheap"][2] & models["full"][2]
        y_v, g_v = y[~te][ok], g[~te][ok]
        cals = {}
        for tier in ("cheap", "full"):
            _, cals[tier] = T.choose_calibrator(models[tier][1][ok], y_v, g_v)   # one map for validation and test
            pv[tier] = cals[tier](models[tier][1][ok])
        gate = A.Gate(pv["cheap"], pv["full"], y_v, T.threshold_at(pv["cheap"], y_v, A.FA),
                      T.threshold_at(pv["full"], y_v, A.FA))
        for fill in fills:
            for kind, factor, value, faults in settings:
                c, f_, no_frame = corrupted_features(full_clean[te], {k: v[te] for k, v in raw.items()}, ids[te], faults, fill)
                pt = {"cheap": cals["cheap"](models["cheap"][0].predict_proba(c)[:, 1]),
                      "full": cals["full"](models["full"][0].predict_proba(np.nan_to_num(f_))[:, 1])}
                pt["full"] = np.where(no_frame, pt["cheap"], pt["full"])      # no camera frame: cheap risk
                for (m, b), (alarm, tracked) in decisions(pv, y_v, pt, gate).items():
                    rows.append(pd.DataFrame({"fold": str(test_grp), "fill": fill, "kind": kind, "factor": factor,
                                              "value": value, "method": m, "budget": b, "id": ids[te], "y": y[te],
                                              "alarm": alarm.astype(int), "tracked": tracked.astype(int),
                                              "no_frame": no_frame.astype(int)}))
        print(f"  held-out checkpoint {test_grp} done ({time.time() - t0:.0f} s)")

    res = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = summarise_results(res)
    summary.to_csv(OUT / "results.csv", index=False)
    write_result(summary, fills, a5_pick, quick, t)
    for fill in fills:
        plot(summary, fill)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Result: {OUT / 'RESULT.md'}")


def summarise_results(res: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(T.SEED)
    clean = res[res.kind == "clean"].set_index(["fill", "method", "budget", "id"]).alarm
    out = []
    for (fill, kind, factor, value, m, b), d in res.groupby(["fill", "kind", "factor", "value", "method", "budget"]):
        ref = clean.loc[[(fill, m, b, i) for i in d.id]].to_numpy()
        fail = d.y.to_numpy() == 1
        a, r = d.alarm.to_numpy()[fail], ref[fail]
        det, det_clean = a.mean(), r.mean()
        boots = []
        for _ in range(T.N_BOOT):
            i = rng.integers(0, len(a), len(a))
            boots.append(a[i].mean() / r[i].mean() if r[i].mean() > 0 else np.nan)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        out.append({"fill": fill, "kind": kind, "factor": factor, "value": value, "method": m, "budget": b,
                    "detection": det, "detection_clean": det_clean, "ratio": det / det_clean if det_clean else np.nan,
                    "ratio_ci_low": lo, "ratio_ci_high": hi, "false_alarm_rate": d.alarm[~fail.astype(bool)].mean(),
                    "tracking_share": d.tracked.mean(), "no_frame_share": d.no_frame.mean(),
                    "passes": bool(det_clean and det / det_clean >= PASS)})
    return pd.DataFrame(out)


def write_result(s: pd.DataFrame, fills, a5_pick, quick, t) -> None:
    real = s[s.kind == "realistic"]
    lines = ["# E13: imperfect sensors (simulator, development data only)\n"]
    if quick:
        lines.append("**QUICK RUN (one held-out checkpoint, realistic only): pipeline check, do not report.**\n")
    lines += [f"How it was run: dated note under E13 in the analysis plan. {t / T.CAN_HZ:.2f} s, 5% false alarms, task "
              "03's random forests trained on clean data; only test inputs corrupted (Rasha's wrapper, frozen settings). "
              f"Pass = detection with faults / clean detection >= {PASS:.2f} on the same attempts. "
              f"A5 at its validation-chosen budget ({a5_pick:.0%}) never uses the camera, so it is not the test.\n"]
    for fill in fills:
        r = real[real.fill == fill]
        hl = r[[(m, b) in HEADLINE for m, b in zip(r.method, r.budget)]]
        verdict = ", ".join(f"{m}@{b:.0%}: {'PASS' if p else 'FAIL'} ({x:.2f})" for m, b, p, x in
                            zip(hl.method, hl.budget, hl.passes, hl.ratio))
        lines += [f"## Realistic setting, fill = {fill}{' (headline)' if fill == 'hold' else ''}\n",
                  f"**Headline: {verdict}.**\n",
                  T.md_table(r.drop(columns=["fill", "kind", "factor", "value"]).round(3)), ""]
        sw = s[(s.kind == "sweep") & (s.fill == fill) & np.array([(m, b) in HEADLINE for m, b in zip(s.method, s.budget)])]
        if len(sw):
            lines += [f"### Sweep (one factor at a time, others at realistic), fill = {fill}\n",
                      T.md_table(sw[["factor", "value", "method", "budget", "detection", "ratio", "ratio_ci_low",
                                     "ratio_ci_high", "false_alarm_rate", "passes"]].round(3)), "",
                      f"Plot: `reports/e13/sweep_{fill}.png`\n"]
    lines.append("Every monitor and setting: `reports/e13/results.csv`.\n")
    (OUT / "RESULT.md").write_text("\n".join(lines), encoding="utf-8")


def plot(s: pd.DataFrame, fill: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sw = s[(s.kind == "sweep") & (s.fill == fill)]
    if sw.empty:
        return
    factors = list(dict.fromkeys(sw.factor))
    fig, axes = plt.subplots(1, len(factors), figsize=(3.2 * len(factors), 3.2), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), factors):
        for m, b in HEADLINE + [("cheap_only", 0.0)]:
            d = sw[(sw.factor == f) & (sw.method == m) & (sw.budget == b)].sort_values("value")
            ax.plot(d.value, d.ratio, marker="o", label=f"{m}@{b:.0%}" if m != "cheap_only" else "cheap only")
        ax.axhline(PASS, color="grey", ls="--", lw=1)
        ax.set_title(f, fontsize=9)
        ax.set_xlabel("value")
    np.atleast_1d(axes)[0].set_ylabel("detection / clean detection")
    np.atleast_1d(axes)[-1].legend(fontsize=7)
    fig.suptitle(f"E13: imperfect sensors (fill = {fill}); dashed line = 90% pass", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"sweep_{fill}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: one held-out checkpoint, realistic only")
    ap.add_argument("--fill", choices=["hold", "nan", "both"], default="both")
    a = ap.parse_args()
    run(["hold", "nan"] if a.fill == "both" else [a.fill], a.quick)
