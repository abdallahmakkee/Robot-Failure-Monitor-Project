"""Task 06 (Rasha): label check for the simulator's automatic failure types (analysis plan E15).

Task 01's cleaning (scripts/clean_eda.py, failure_type) labels every failed Can attempt from the can's height alone:
    never lifted          the can never rose more than 5 cm above its resting height
    lifted then dropped   it rose, then ended within 2 cm of the table or fell 8 cm or more after its highest point
    lifted, not placed    it rose and did neither (still held, or left somewhere above the table), not a success
E15 trusts these types only if a person watching the replays agrees on at least 27 of 30 (10 per type); otherwise
per-type results are reported for the watched sample only.

Steps (project environment):
    python scripts/task06_label_check.py pick       chooses the 30 attempts (development data only, seeded) and writes
                                                    reports/task06/label_sheet.csv   blank sheet, clips in random order
                                                    reports/task06/key/label_key.csv the answers (do not open first)
                                                    It also re-computes each picked attempt's type from the raw file
                                                    with task 01's rule, to confirm the stored label is that rule's.
    (render the clips: sim/render_label_clips.py, simulator environment; the clips show no label)
    (watch every clip and fill in watched_type for each row of label_sheet.csv)
    python scripts/task06_label_check.py score      agreement table and verdict -> reports/task06/label_check.md

Blind by design: the clips carry only a clip number and the time, clip order is random, and the sheet does not show
the automatic type. "unclear" is allowed and counts as a disagreement (the conservative choice).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CFG = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))
SEED = CFG["bootstrap"]["seed"]
CAN_DATA = ROOT / "data" / "raw" / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5"
OUT = ROOT / "reports" / "task06"
KEY = OUT / "key" / "label_key.csv"
SHEET = OUT / "label_sheet.csv"
TYPES = ["never lifted", "lifted then dropped", "lifted, not placed"]
WATCH_OPTIONS = TYPES + ["success", "unclear"]
PER_TYPE, AGREE_NEEDED = 10, 27


def recompute_types(demos: list[str]) -> dict:
    """Task 01's own code (scripts/clean_eda.py) on the raw file: the same can-position columns
    (find_can_slices), the same resting height (median can height at step 0 over all 3,900 attempts) and the same
    rule (failure_type). Returns the type it gives each of the given attempts."""
    import clean_eda as ce

    D = ce.load_robomimic()
    assert len(D["demo"]) == 3900, "clean_eda opened a file other than the Can MG file (3,900 attempts)"
    pos_sl, _, _ = ce.find_can_slices(D["obj"])
    can_z = D["obj"][:, :, pos_sl][:, :, 2]
    rest_z = float(np.median(can_z[:, 0]))
    success = (D["rewards"] > 0).any(axis=1)
    idx = {d: i for i, d in enumerate(D["demo"])}
    return {d: ce.failure_type(can_z[idx[d]], bool(success[idx[d]]), rest_z) for d in demos}


def pick() -> None:
    meta = pd.read_csv(ROOT / "data" / "processed" / "robomimic_attempts_clean.csv")
    split = pd.read_csv(ROOT / "data" / "splits" / "robomimic_splits.csv")[["demo", "split"]]
    dev = meta.merge(split, on="demo")
    dev = dev[dev.split == "dev"]
    rng = np.random.default_rng(SEED)
    parts = []
    for t in TYPES:
        pool = dev[dev.failure_type_estimate == t].sort_values("demo")
        parts.append(pool.iloc[np.sort(rng.choice(len(pool), PER_TYPE, replace=False))])
    key = pd.concat(parts, ignore_index=True)
    key = key.iloc[rng.permutation(len(key))].reset_index(drop=True)
    key.insert(0, "clip", [f"clip_{i + 1:02d}" for i in range(len(key))])
    key = key[["clip", "demo", "checkpoint", "failure_type_estimate", "can_max_lift_m"]]
    # Confirm the stored labels are task 01's rule applied to the raw readings.
    rec = recompute_types(key.demo.tolist())
    key["recomputed_type"] = key.demo.map(rec)
    key["recomputed_matches"] = key.recomputed_type == key.failure_type_estimate
    KEY.parent.mkdir(parents=True, exist_ok=True)
    key.to_csv(KEY, index=False)
    sheet = pd.DataFrame({"clip": key["clip"], "watched_type": "", "sure": "", "what_happened": ""})
    sheet.to_csv(SHEET, index=False)
    print(f"{len(key)} clips: {key.failure_type_estimate.value_counts().to_dict()}")
    print(f"stored label = task 01's rule on the raw can height: {int(key.recomputed_matches.sum())}/{len(key)}")
    print(f"sheet: {SHEET}\nkey (do not open before watching): {KEY}")


def wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.959964
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def score() -> None:
    key = pd.read_csv(KEY)
    sheet = pd.read_csv(SHEET, dtype=str).fillna("")
    sheet["watched_type"] = sheet.watched_type.str.strip()
    bad = sheet[~sheet.watched_type.isin(WATCH_OPTIONS)]
    if len(bad):
        sys.exit(f"fill in watched_type for every clip with one of {WATCH_OPTIONS}; missing or unknown: "
                 f"{bad['clip'].tolist()}")
    d = key.merge(sheet, on="clip", validate="one_to_one")
    assert len(d) == len(key) == PER_TYPE * len(TYPES)
    d["agree"] = d.watched_type == d.failure_type_estimate
    k, n = int(d.agree.sum()), len(d)
    lo, hi = wilson(k, n)
    table = pd.crosstab(d.failure_type_estimate, d.watched_type).reindex(index=TYPES, columns=WATCH_OPTIONS,
                                                                       fill_value=0)
    per = d.groupby("failure_type_estimate").agree.agg(["sum", "size"]).reindex(TYPES)
    verdict = ("use the automatic types (agreement at least 27 of 30)" if k >= AGREE_NEEDED else
               "report per-type results only for the watched sample, and say so (agreement below 27 of 30)")
    lines = [
        "# Task 06: label check of the automatic failure types (simulator, development data)\n",
        f"30 development attempts, 10 per automatic type, chosen at random (seed {SEED}), replayed from the recorded "
        "simulator states and watched blind: the clips show no label, in random order, and the sheet does not "
        "show the automatic type. 'unclear' counts as a disagreement.\n",
        f"**Agreement: {k} of {n}** ({k / n:.0%}, 95% Wilson interval {lo:.0%}-{hi:.0%}). Plan rule (E15): "
        f"{verdict}.\n",
        f"Stored labels re-computed from the raw can height with task 01's rule: "
        f"{int(key.recomputed_matches.sum())} of {n} match.\n",
        "## Automatic type (rows) against watched type (columns)\n",
        "| automatic \\ watched | " + " | ".join(WATCH_OPTIONS) + " |",
        "|---|" + "---|" * len(WATCH_OPTIONS)]
    lines += [f"| {t} | " + " | ".join(str(int(v)) for v in table.loc[t]) + " |" for t in TYPES]
    lines += ["\n## Per automatic type\n", "| type | agree | of |", "|---|---|---|"]
    lines += [f"| {t} | {int(per.loc[t, 'sum'])} | {int(per.loc[t, 'size'])} |" for t in TYPES]
    dis = d[~d.agree]
    if len(dis):
        lines += ["\n## Disagreements\n", "| clip | attempt | checkpoint | automatic | watched | can max lift (m) | "
                  "what happened |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {r.clip} | {r.demo} | {r.checkpoint} | {r.failure_type_estimate} | {r.watched_type} | "
                  f"{r.can_max_lift_m:.3f} | {r.what_happened} |" for r in dis.itertuples()]
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "label_check_results.csv", index=False)
    (OUT / "label_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["pick", "score"])
    {"pick": pick, "score": score}[ap.parse_args().step]()
