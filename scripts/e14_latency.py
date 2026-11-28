"""E14 (analysis plan, plan test 4): is the prediction time per step inside the Docker API on a laptop CPU under 10 ms?

Sends real development attempts (never the lockbox) to the running API one step at a time, as a robot would at 20 Hz,
and times every POST /session/{id}/step round trip on one kept-open connection. Steps where a check runs (the frozen
real-arm model checks once, at 5 s = step 100) are reported separately, because only those run the model.

Steps (project environment, Docker Desktop running):
    docker run --rm -d -p 8000:8000 --name rfm robot-monitor
    python scripts/e14_latency.py                      (default 30 attempts x 100 steps, as fast as possible)
    python scripts/e14_latency.py --paced              (same, sending at 20 Hz like the robot)
    docker stop rfm
Writes reports/e14/RESULT_<tag>.md, latency_<tag>.csv, e14_latency_<tag>.png.

Inside the container (no Windows-to-Docker port forwarding in the way; the container has no data, so the readings
are saved on the host first and copied in):
    python scripts/e14_latency.py --save-readings reports/e14/readings.json --tag host
    docker cp scripts/e14_latency.py rfm:/tmp/e14_latency.py
    docker cp reports/e14/readings.json rfm:/tmp/readings.json
    docker exec -w /app rfm python /tmp/e14_latency.py --readings /tmp/readings.json --out /tmp/e14 --tag inside
    docker cp rfm:/tmp/e14/. reports/e14/
Nov 28: the first runs (burst, paced) took about 46 ms on steps where the model does not run, so the time was
transport, not prediction; TCP_NODELAY (no Nagle delay on small requests) is now set and the inside-container run
separates the API's own time from Docker Desktop's port forwarding.

Pre-registered outcomes (analysis plan E14): 99th percentile under 10 ms: pass. Median under 10 ms but 99th above:
pass, not conclusive; report the tail. Median above 10 ms: fail; simplify the model or features.
The round trip includes the HTTP call on the same laptop, so it is an upper bound on the prediction time itself.
"""
from __future__ import annotations

import argparse
import http.client
import json
import platform
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "reports" / "e14"
STEPS = 100                     # up to and including the real-arm check at 5 s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--attempts", type=int, default=30)
    ap.add_argument("--paced", action="store_true", help="send at 20 Hz (one step every 50 ms), like the robot")
    ap.add_argument("--tag", help="name for the output files (default: burst or paced)")
    ap.add_argument("--readings", help="JSON from --save-readings: use these attempts instead of reading the data")
    ap.add_argument("--save-readings", help="also save the chosen attempts' readings to this JSON file")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)

    import socket
    u = urlparse(a.api)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=30)
    conn.connect()
    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # no Nagle wait on small requests

    def call(method: str, path: str, body: dict | None = None) -> tuple[dict, float]:
        data = json.dumps(body).encode() if body is not None else None
        t0 = time.perf_counter()
        conn.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
        r = conn.getresponse()
        payload = json.loads(r.read())
        return payload, (time.perf_counter() - t0) * 1000.0

    if a.readings:
        saved = json.loads(Path(a.readings).read_text())
        ids = np.array(saved["ids"])
        X = np.array(saved["readings"], dtype=float)
        pick = np.arange(len(ids))
    else:
        from features.build import load_prefix
        split = pd.read_csv(ROOT / "data" / "splits" / "armnetbench_splits.csv")
        dev = set(split.loc[split.split == "dev", "episode_index"])
        ids, X, _ = load_prefix("armnetbench", "cheap", STEPS)
        rows = [i for i, e in enumerate(ids) if e in dev]
        pick = np.random.default_rng(1).choice(rows, a.attempts, replace=False)
        if a.save_readings:
            Path(a.save_readings).parent.mkdir(parents=True, exist_ok=True)
            Path(a.save_readings).write_text(json.dumps(
                {"ids": [int(ids[i]) for i in pick], "readings": [X[i, :, :12].tolist() for i in pick]}))

    # warm-up: the first prediction loads the frozen model; that one-off load is not a per-step cost
    sid = call("POST", "/session", {"dataset": "armnetbench"})[0]["session_id"]
    for r in X[pick[0], :, :12]:
        call("POST", f"/session/{sid}/step", {"readings": r.tolist()})
    call("DELETE", f"/session/{sid}")
    health = call("GET", "/health")[0]["datasets"]["armnetbench"]

    recs = []
    for k, i in enumerate(pick):
        sid = call("POST", "/session", {"dataset": "armnetbench"})[0]["session_id"]
        for step, r in enumerate(X[i, :, :12], start=1):
            t_send = time.perf_counter()
            reply, ms = call("POST", f"/session/{sid}/step", {"readings": r.tolist()})
            recs.append({"attempt": int(ids[i]), "step": step, "ms": ms, "check": bool(reply.get("checked_now"))})
            if a.paced:
                time.sleep(max(0.0, 0.05 - (time.perf_counter() - t_send)))
        call("DELETE", f"/session/{sid}")
        print(f"attempt {k + 1}/{len(pick)} done", end="\r", flush=True)
    print()
    conn.close()

    df = pd.DataFrame(recs)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or ("paced" if a.paced else "burst")
    df.to_csv(out / f"latency_{tag}.csv", index=False, lineterminator="\n")

    def q(s: pd.Series) -> dict:
        return {"n": len(s), "median": s.median(), "p95": s.quantile(0.95), "p99": s.quantile(0.99), "max": s.max()}

    allq, chk, other = q(df.ms), q(df.ms[df.check]), q(df.ms[~df.check])
    if allq["p99"] < 10:
        verdict = "PASS: 99th percentile under 10 ms"
    elif allq["median"] < 10:
        verdict = "PASS, NOT CONCLUSIVE: median under 10 ms but the 99th percentile is above; the tail is reported"
    else:
        verdict = "FAIL: median above 10 ms; simplify the model or features"

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot = True
    except ImportError:                       # the API image has no matplotlib: table only
        plot = False
    if plot:
        fig, ax = plt.subplots(figsize=(8, 4))
        hi = max(55.0, float(df.ms.quantile(0.999)) * 1.1)
        ax.hist(df.ms.clip(upper=hi), bins=80, color="#4C72B0", alpha=0.85)
        for v, name, ls in [(allq["median"], "median", "-"), (allq["p95"], "95th", "--"), (allq["p99"], "99th", ":")]:
            ax.axvline(v, color="black", ls=ls, lw=1, label=f"{name} {v:.2f} ms")
        ax.axvline(10, color="#C44E52", lw=1.5, label="10 ms target")
        ax.axvline(50, color="#DD8452", lw=1.5, label="50 ms (one step at 20 Hz)")
        ax.set_xlabel("round trip per step (ms)")
        ax.set_ylabel("steps")
        ax.set_title(f"E14: per-step latency, Docker API, real arm frozen M3_gbt_grip ({tag})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"e14_latency_{tag}.png", dpi=130)
        plt.close(fig)

    fmt = lambda d: f"{d['n']} | {d['median']:.2f} | {d['p95']:.2f} | {d['p99']:.2f} | {d['max']:.2f}"  # noqa: E731
    lines = [
        f"# E14: latency per step inside the Docker API ({tag})", "",
        f"Run {time.strftime('%Y-%m-%d %H:%M')} on {platform.platform()}, {platform.processor() or 'CPU'}; "
        f"API {a.api}, model {health.get('model')} (frozen {health.get('frozen')}), check at step(s) "
        f"{health.get('check_steps')}. {a.attempts} development attempts x {STEPS} steps, "
        + ("sent at 20 Hz like the robot." if a.paced else "sent back to back (worst case for queueing).")
        + (" Sent from inside the container (no port forwarding)." if a.readings else " Sent from the host through Docker's port mapping.")
        + " TCP_NODELAY on.",
        "Each time is the full HTTP round trip on the same laptop, so it is an upper bound on the prediction time. "
        "The one-off model load on the first prediction is excluded (warm-up attempt).", "",
        f"**{verdict}.**", "",
        "| Steps | n | median ms | 95th ms | 99th ms | max ms |", "|---|---|---|---|---|---|",
        f"| all | {fmt(allq)} |", f"| check steps (model runs) | {fmt(chk)} |", f"| other steps | {fmt(other)} |", "",
        f"![latency](e14_latency_{tag}.png)" if plot else "", "",
    ]
    (out / f"RESULT_{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[5:12]))
    print(f"wrote {out}/ (RESULT_{tag}.md, latency_{tag}.csv" + (f", e14_latency_{tag}.png)" if plot else ")"))


if __name__ == "__main__":
    main()
