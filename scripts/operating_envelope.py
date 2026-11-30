"""Where the real-arm monitor stays useful: the deployment bar across cell speeds and failure rates (added Nov 30).

Added after the lockbox run, at the rubric's request to use the observed trade-off to say where the system is useful.
It is arithmetic on rates already recorded, not a new test: the frozen model's and R1's detection and false-alarm
rates on the lockbox at each recorded threshold (reports/lockbox/results.json), the E16 saved share, and the project's
own cell model (evaluation.costs.cell_outcomes, the formula E18 uses). It varies only the cell: attempts per hour and
failure rate. The bar stays fixed (at least 12 resets prevented per 8-h shift, at most 6 false alarms per hour).
Point estimates only: the lockbox intervals are wide (E18), so a cell near an edge is not a clear pass.
    python scripts/operating_envelope.py        writes reports/lockbox/operating_envelope.md (and .csv)
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import costs as C  # noqa: E402

OUT = ROOT / "reports" / "lockbox"
RATES = [10, 20, 30, 45, 60, 90, 120, 180, 300]
FAIL = [0.05, 0.10, 0.20]
POINTS = {"fa05": "5% target", "fa10": "10% target (headline)", "fa20": "20% target", "bar": "bar's 2.1% target"}


def main() -> None:
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    cfg = C.load_config(ROOT / "configs" / "costs_and_bar.json")
    cell0, bar = cfg["cell"], cfg["bar"]
    sv = pd.read_csv(ROOT / "reports/e16/saved.csv").query("dataset == 'armnetbench' and failures == 'all failures'")
    share = sv.set_index("model").saved_share_of_caught.to_dict()
    rows = []
    for m in res["E1"]["monitors"]:
        for key, label in POINTS.items():
            tpr, fpr = m[f"detection_{key}"], m[f"false_alarm_rate_{key}"]
            for fr in FAIL:
                for aph in RATES:
                    o = C.cell_outcomes(tpr, fpr, replace(cell0, attempts_per_hour=aph, failure_rate=fr),
                                        share[m["monitor"]])
                    ok = (o["resets_prevented_per_shift"] >= bar.min_resets_prevented_per_shift
                          and o["false_alarms_per_hour"] <= bar.max_false_alarms_per_hour)
                    rows.append({"monitor": m["monitor"], "threshold": label, "detection": tpr, "false_alarm_rate": fpr,
                                 "failure_rate": fr, "attempts_per_hour": aph,
                                 "resets_prevented_per_shift": o["resets_prevented_per_shift"],
                                 "false_alarms_per_hour": o["false_alarms_per_hour"], "meets_bar": ok})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "operating_envelope.csv", index=False, lineterminator="\n")
    L = ["# Where the real-arm monitor stays useful (added Nov 30, after the lockbox)", "",
         "Arithmetic on the lockbox rates already recorded (`results.json`), the E16 saved share and the cell model "
         "E18 uses (`evaluation.costs.cell_outcomes`); only the cell's speed and failure rate vary. **Not a new test; "
         "point estimates only** (the lockbox intervals are wide). Script: `scripts/operating_envelope.py`.", "",
         "Bar: at least 12 resets prevented per 8-h shift **and** at most 6 false alarms per hour. A cell meets it when "
         "it has enough failures to prevent (slow cells do not) and few enough successes to raise false alarms on "
         "(fast cells do not).", ""]
    for mon in d.monitor.unique():
        L += [f"## {mon}", "", "Cell speeds (attempts per hour) that meet the bar, by threshold and failure rate:", "",
              "| Threshold | Detection | False alarms | " + " | ".join(f"{int(f * 100)}% failures" for f in FAIL) + " |",
              "|---|---|---|" + "---|" * len(FAIL)]
        for key, label in POINTS.items():
            x = d[(d.monitor == mon) & (d.threshold == label)]
            cells = []
            for fr in FAIL:
                ok = x[(x.failure_rate == fr) & x.meets_bar].attempts_per_hour.tolist()
                cells.append(f"{min(ok)}-{max(ok)}" if ok else "none")
            L.append(f"| {label} | {100 * x.detection.iloc[0]:.1f}% | {100 * x.false_alarm_rate.iloc[0]:.1f}% | "
                     + " | ".join(cells) + " |")
        L.append("")
    L += [f"Speeds tried: {RATES} attempts per hour. The reference cell (300 per hour, 5% failures) is the one E18 "
          "judged; full grid in `operating_envelope.csv`."]
    (OUT / "operating_envelope.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
