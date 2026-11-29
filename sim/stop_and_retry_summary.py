"""Task 05 (Rasha): summary of a stop-and-retry run (sim/stop_and_retry.py).

Reads experiments/results/stop_and_retry/{attempts,stops,run_info}_<tag>.csv/json and writes
reports/closed_loop/stop_and_retry_<tag>.csv and .md:
    - per setup: successful picks per hour with a bootstrap 95% interval over attempts (1,000 resamples, seed from
      the config), picks, stops, retries that ended in a pick, manual resets. The unmonitored run on the same seed
      says what the robot would have done alone, so a stop counts as a caught failure if that run failed and as a
      needless stop if it succeeded (the same seed gives the same scene and, for a deterministic policy, the same
      first try up to the stop);
    - paired differences in picks per hour (same seeds) for each monitor against no monitor, and model vs rule;
    - measured stop time: hold until still + return home, in simulated seconds (median, 95th percentile, max), and
      the API's round trip per step.
Usage: python sim/stop_and_retry_summary.py --tag <tag>
       python sim/stop_and_retry_summary.py --tag <tag> <tag> ... --out <name>      # one run made in several parts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs" / "costs_and_bar.json").read_text(encoding="utf-8"))
SEED, N_BOOT = CFG["bootstrap"]["seed"], CFG["bootstrap"]["resamples"]
RUNS = ROOT / "experiments" / "results" / "stop_and_retry"
OUT = ROOT / "reports" / "closed_loop"
HZ = 20


def per_hour(d: pd.DataFrame) -> float:
    return 3600 * d.picked.sum() / d.seconds.sum()


def md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def plot_time(tb: pd.DataFrame, path: Path, tag: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#4C9F70", "#4878CF", "#E1A23A", "#C44E52"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    left = np.zeros(len(tb))
    for c, col in zip(tb.columns, colors):
        ax.barh(tb.index, tb[c], left=left, color=col, label=c)
        left += tb[c].to_numpy()
    ax.set_xlabel("hours")
    ax.set_title(f"Where the time went, stop-and-retry run {tag}")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)   # below: never over a bar
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


SAME = ("setups", "timeout_step", "reset_seconds", "hz", "horizon", "max_retries", "realtime",
        "disturbances_sha256", "disturbances_frozen")


def load_parts(tags: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The attempts, stops and run info of a run made in one or several parts (tags). Parts must have the same settings
    and cover consecutive seeds without overlap. Over several parts the API times cannot be pooled (only their
    quantiles are saved), so the slowest part's are given; minutes are summed."""
    infos = [json.loads((RUNS / f"run_info_{t}.json").read_text(encoding="utf-8")) for t in tags]
    order = np.argsort([i["first_seed"] for i in infos])
    tags, infos = [tags[k] for k in order], [infos[k] for k in order]
    for t, a, b in zip(tags[1:], infos, infos[1:]):
        if a["first_seed"] + a["attempts"] != b["first_seed"]:
            raise SystemExit(f"{t}: seeds must follow the part before without a gap or overlap")
    for t, i in zip(tags, infos):
        bad = [k for k in SAME if i.get(k) != infos[0].get(k)]
        if Path(i["policy"]).name != Path(infos[0]["policy"]).name:
            bad.append("policy")
        if bad:
            raise SystemExit(f"{t}: different {', '.join(bad)} from {tags[0]}; not one run")
    att = pd.concat([pd.read_csv(RUNS / f"attempts_{t}.csv") for t in tags], ignore_index=True)
    for s, d in att.groupby("setup"):
        want = sum(i["attempts"] for i in infos)
        if len(d) != want or d.seed.nunique() != want:
            raise SystemExit(f"{s}: {d.seed.nunique()} seeds in {len(d)} rows, expected {want} of each")
    files = [RUNS / f"stops_{t}.csv" for t in tags]
    stops = [pd.read_csv(f) for f in files if f.exists()]
    st = pd.concat(stops, ignore_index=True) if stops else pd.DataFrame()
    lat = [i["api_latency_ms"] for i in infos if i.get("api_latency_ms")]
    info = {**infos[0], "attempts": sum(i["attempts"] for i in infos),
            "api_calls": sum(i.get("api_calls", 0) for i in infos),
            "minutes": round(sum(i["minutes"] for i in infos), 1), "parts": tags,
            "api_latency_ms": {k: max(x[k] for x in lat) for k in lat[0]} if lat else None}
    return att, st, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, nargs="+", help="one tag, or the tags of a run made in several parts")
    ap.add_argument("--out", help="name of the summary (needed with several tags)")
    a = ap.parse_args()
    if len(a.tag) > 1 and not a.out:
        ap.error("several tags need --out")
    tag = a.out or a.tag[0]
    att, st, info = load_parts(a.tag)
    seeds = np.sort(att.seed.unique())
    rng = np.random.default_rng(SEED)
    boots = [rng.choice(seeds, len(seeds)) for _ in range(N_BOOT)]
    by = {s: d.set_index("seed").loc[seeds] for s, d in att.groupby("setup")}
    # Ground truth per seed from the unmonitored run: would the robot have picked the can on its own?
    alone = by["none"].picked if "none" in by else None
    rows = []
    for s, d in by.items():
        ph = [per_hour(d.loc[b]) for b in boots]
        stopped = d.stops > 0
        row = {"setup": s, "attempts": len(d), "picks": int(d.picked.sum()), "picks_per_hour": per_hour(d),
               "ci_low": np.percentile(ph, 2.5), "ci_high": np.percentile(ph, 97.5), "stops": int(d.stops.sum()),
               "retries_that_picked": int((d.picked & (d.tries > 1)).sum()),
               "person_called_after_3_stops": int(d.person_called_after_stops.sum()),
               "manual_resets": int(d.manual_reset.sum())}
        if alone is not None:
            row["stopped_would_fail_alone"] = int((stopped & ~alone).sum())       # failures caught
            row["stopped_would_succeed_alone"] = int((stopped & alone).sum())      # needless stops (first try)
            row["failures_alone_rescued"] = int((~alone & d.picked).sum())
        rows.append(row)
    table = pd.DataFrame(rows)
    diffs = []
    pairs = [(m, "none") for m in by if m != "none"] + [("M2_rf_full", "rule_R11"), ("M2_rf_full", "timeout"),
                                                         ("rule_R11", "timeout")]
    for a, b in pairs:
        if a in by and b in by:
            dv = [per_hour(by[a].loc[x]) - per_hour(by[b].loc[x]) for x in boots]
            lo, hi = np.percentile(dv, [2.5, 97.5])
            diffs.append({"comparison": f"{a} - {b}", "difference": per_hour(by[a]) - per_hour(by[b]),
                          "ci_low": lo, "ci_high": hi,
                          "verdict": f"{a} more" if lo > 0 else (f"{b} more" if hi < 0 else "no clear difference")})
    diffs = pd.DataFrame(diffs)
    # Where the time went (E3 plot): each attempt's seconds, by what happened to it
    tb = []
    for s, d in by.items():
        stopped = d.stops > 0
        lone = alone if alone is not None else pd.Series(False, index=d.index)
        cats = {"successful cycles": d.picked & ~stopped,
                "stops that saved a pick": d.picked & stopped & ~lone,
                "needless stops (would have picked alone)": stopped & lone,
                "failures needing a person": ~d.picked & ~(stopped & lone)}
        tb.append({"setup": s, **{c: d.seconds[m].sum() / 3600 for c, m in cats.items()}})
    tb = pd.DataFrame(tb).set_index("setup")
    plot_time(tb, OUT / f"stop_and_retry_{tag}_time.png", tag)
    text = [f"# Stop-and-retry loop, run `{tag}` (simulator)\n",
            f"Policy: `{info['policy']}`. {info['attempts']} attempts per setup, seeds {info['first_seed']}.."
            f"{info['first_seed'] + info['attempts'] - 1}, the same for every setup. Up to {info['max_retries']} "
            f"retries; horizon {info['horizon']} steps per try; manual reset {info['reset_seconds']} s; timeout "
            f"(R0) at step {info['timeout_step']}. Monitors frozen on development data. Run time {info['minutes']} min.\n",
            "## Successful picks per hour\n", md(table.round(2)), "\n\n## Paired differences (same seeds)\n",
            md(diffs.round(2)) if len(diffs) else "(none)",
            "\n\n## Where the time went (hours, all attempts of each setup)\n",
            md(tb.reset_index().round(3)), f"\n\nPlot: `stop_and_retry_{tag}_time.png`.",
            f"\n\nDisturbances: {'frozen' if info.get('disturbances_frozen') else '**not frozen** (pipeline check only)'}"
            f", settings sha256 `{info.get('disturbances_sha256', '?')[:12]}`. Paced at 20 Hz wall clock: "
            f"{'yes' if info.get('realtime') else 'no (as fast as the simulator runs; the API is still asked at every step)'}."]
    if len(st):
        st["stop_s"] = st.stop_steps / HZ
        st["home_s"] = st.home_steps / HZ
        st["total_s"] = st.stop_s + st.home_s
        q = st[["stop_s", "home_s", "total_s"]].describe(percentiles=[0.5, 0.95]).T[["count", "50%", "95%", "max"]]
        text += ["\n\n## Measured stop time (simulated seconds): hold until still, then back home\n",
                 md(q.reset_index().rename(columns={"index": "phase"}).round(2)),
                 f"\n\nCaps hit: hold {int(st.stop_capped.sum())}, return home {int(st.home_capped.sum())} "
                 f"(of {len(st)} stops)."]
    if info.get("api_latency_ms"):
        lat = info["api_latency_ms"]
        text.append(f"\n\nAPI round trip per step ({info['api_calls']} calls): median {lat['median']:.1f} ms, "
                    f"99th percentile {lat['p99']:.1f} ms, max {lat['max']:.1f} ms (20 Hz leaves 50 ms per step)."
                    + (" Each is the slowest part's." if len(info["parts"]) > 1 else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"stop_and_retry_{tag}.csv", index=False, float_format="%.3f")
    (OUT / f"stop_and_retry_{tag}.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
