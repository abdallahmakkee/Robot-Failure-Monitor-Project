"""End-to-end check of a running failure-monitor API (Checklist item 12, Abdallah): startup, 10 real attempts
streamed step by step, result consistency with the frozen model, invalid requests, and speed.

Works against any running API: started locally (uvicorn serving.api:app --port 8000) or the Docker container
(docker run --rm -p 8000:8000 robot-failure-monitor). The expected answers are computed WITHOUT the API: the frozen
bundle named in configs/frozen_model.json scores the experiment's own feature rows (features.build + the E21
gripper features), so a wrong feature order, wrong channel or wrong model in the API shows up as a mismatch.

Attempts: 10 development attempts of the real arm (split "dev" only; the lockbox is never read), drawn with the
project seed, 5 that failed and 5 that succeeded, all still running at the 5 s check.

    python scripts/e2e_api_check.py                         API at http://127.0.0.1:8000
    python scripts/e2e_api_check.py --api http://HOST:PORT  e.g. the container
Writes reports/e2e/e2e_api_check.md (PASS/FAIL per check) and exits 1 if anything fails.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = ROOT / "reports" / "e2e"
FROZEN = ROOT / "configs" / "frozen_model.json"
N_EACH, SEED, STEPS = 5, 490, 100          # 5 failures + 5 successes; the frozen model checks at 5 s = 100 steps


def call(api: str, method: str, path: str, body=None) -> tuple[int, dict]:
    req = urllib.request.Request(api + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def pick_attempts() -> pd.DataFrame:
    meta = pd.read_csv(ROOT / "data/processed/armnetbench_episodes_clean.csv")
    split = pd.read_csv(ROOT / "data/splits/armnetbench_splits.csv")[["episode_index", "split"]]
    m = meta.merge(split, on="episode_index")
    m = m[(m.split == "dev") & (m["running_at_5s"] == 1)]
    assert (m.split == "dev").all()
    rng = np.random.default_rng(SEED)
    pick = [g.iloc[rng.choice(len(g), N_EACH, replace=False)] for _, g in m.groupby("success")]
    return pd.concat(pick).sort_values("episode_index")


def expected(ids: np.ndarray) -> tuple[dict, np.ndarray, float]:
    """Frozen model's score and alarm on the experiment's feature rows, and each attempt's raw readings."""
    import joblib
    from features.build import build_features, load_prefix
    from task07_gbt import gripper_features

    entry = json.loads(FROZEN.read_text(encoding="utf-8"))["models"]["armnetbench/cheap"]
    b = joblib.load(ROOT / entry["file"])
    assert b["prefix_steps"] == STEPS
    kept, X, ch = load_prefix("armnetbench", "cheap", STEPS)
    pos = {k: i for i, k in enumerate(kept)}
    F = np.hstack([build_features("armnetbench", "cheap", STEPS).loc[ids].to_numpy(),
                   gripper_features(STEPS, pd.Series(ids))])
    score = b["model"].predict_proba(F)[:, 1]
    thr = b["thresholds"][b["operating_point"]]
    raw = np.stack([X[pos[i], :, :12] for i in ids])          # what a caller sends: 6 positions + 6 commands
    return {int(i): float(s) for i, s in zip(ids, score)}, raw, float(thr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    api = a.api.rstrip("/")
    rows: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        rows.append((name, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + name + ": " + detail, flush=True)

    # 1. startup
    t0 = time.perf_counter()
    while True:
        try:
            code, h = call(api, "GET", "/health")
            break
        except (urllib.error.URLError, ConnectionError):
            if time.perf_counter() - t0 > 60:
                check("API starts and answers /health", False, f"no answer from {api} within 60 s")
                return finish(rows, api)
            time.sleep(1)
    check("API starts and answers /health", code == 200 and h.get("status") == "ok", f"HTTP {code}, status {h.get('status')}")

    # 2-3. ten attempts, step by step, against the frozen model
    att = pick_attempts()
    ids = att.episode_index.to_numpy()
    exp, raw, thr = expected(ids)
    code, s = call(api, "POST", "/session", {"dataset": "armnetbench", "note": "e2e check"})
    check("Real arm serves the frozen model", code == 200 and s.get("model") == "M3_gbt_grip" and s.get("frozen") is True
          and s.get("check_steps") == [STEPS], f"model {s.get('model')}, frozen {s.get('frozen')}, check steps {s.get('check_steps')}")
    call(api, "DELETE", f"/session/{s.get('session_id')}")
    lat, table = [], []
    for k, ep in enumerate(ids):
        sid = call(api, "POST", "/session", {"dataset": "armnetbench", "note": f"e2e episode {ep}"})[1]["session_id"]
        result = None
        for t in range(STEPS):
            t1 = time.perf_counter()
            code, r = call(api, "POST", f"/session/{sid}/step", {"readings": [float(v) for v in raw[k, t]]})
            lat.append((time.perf_counter() - t1) * 1000)
            if code != 200:
                break
            if r["checked_now"]:
                result = r["latest_check"]
        call(api, "DELETE", f"/session/{sid}")
        ok = result is not None and abs(result["risk"] - exp[int(ep)]) < 1e-9 and result["alarm"] == (exp[int(ep)] > thr) \
            and abs(result["threshold"] - thr) < 1e-12 and 0 <= result.get("probability", -1) <= 1
        table.append({"episode": int(ep), "outcome": "failed" if att.success.iloc[k] == 0 else "succeeded",
                      "api_risk": None if result is None else round(result["risk"], 6), "frozen_model_risk": round(exp[int(ep)], 6),
                      "api_alarm": None if result is None else result["alarm"], "expected_alarm": bool(exp[int(ep)] > thr),
                      "probability": None if result is None else round(result.get("probability", float("nan")), 3),
                      "match": ok})
    t = pd.DataFrame(table)
    check("10 attempts streamed step by step: API = frozen model", bool(t.match.all()),
          f"{int(t.match.sum())} of {len(t)} match (risk to 1e-9, same alarm, threshold {thr:.4f})")
    whole = [call(api, "POST", "/predict", {"dataset": "armnetbench", "readings": raw[k].tolist()})[1] for k in range(len(ids))]
    same = all(w["checks"] and abs(w["checks"][0]["risk"] - exp[int(e)]) < 1e-9 for w, e in zip(whole, ids))
    check("Whole-prefix /predict gives the same answers", same, "10 of 10" if same else "mismatch")

    # 4. invalid requests are refused cleanly, and the server keeps working
    bad = [("unknown session", "POST", "/session/nope/step", {"readings": [0.0] * 12}, 404),
           ("wrong number of readings", "POST", "/session/{sid}/step", {"readings": [0.0] * 5}, 422),
           ("text instead of numbers", "POST", "/session/{sid}/step", {"readings": ["a"] * 12}, 422),
           ("unknown dataset", "POST", "/session", {"dataset": "mars"}, 422),
           ("empty body", "POST", "/predict", {}, 422)]
    sid = call(api, "POST", "/session", {"dataset": "armnetbench"})[1]["session_id"]
    got = []
    for name, m, path, body, want in bad:
        c, _ = call(api, m, path.replace("{sid}", sid), body)
        got.append(f"{name} -> {c}")
        check(f"Invalid request refused: {name}", c == want, f"HTTP {c} (expected {want})")
    code, short = call(api, "POST", "/predict", {"dataset": "armnetbench", "readings": raw[0, :10].tolist()})
    check("Too-short attempt gives no check and says why", code == 200 and short["checks"] == [] and bool(short.get("note")),
          short.get("note") or "")
    check("Server still healthy after bad requests", call(api, "GET", "/health")[0] == 200, "/health 200")

    # 5. speed
    lat = np.array(lat)
    check("Per-step round trip fits a 20 Hz loop (50 ms)", float(np.percentile(lat, 99)) < 50,
          f"median {np.median(lat):.1f} ms, 99th percentile {np.percentile(lat, 99):.1f} ms, max {lat.max():.1f} ms, {len(lat)} calls")
    finish(rows, api, t)


def finish(rows, api, t: pd.DataFrame | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    passed = all(ok for _, ok, _ in rows)
    lines = ["# End-to-end API check (Checklist item 12)", "",
             f"Run {time.strftime('%Y-%m-%d %H:%M')} against `{api}` from {platform.system()} {platform.release()}, "
             f"Python {platform.python_version()}. Script: `scripts/e2e_api_check.py`. Development attempts only; the "
             "lockbox is not read.", "", "The frozen model was trained on these development attempts, so its alarms here say nothing about accuracy (held-out results: README and the lockbox). This check is about the API: it must give exactly the frozen model's answer.", "", f"**Overall: {'PASS' if passed else 'FAIL'}** ({sum(ok for _, ok, _ in rows)} of {len(rows)} checks)", "",
             "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in rows]
    if t is not None:
        lines += ["", "## The 10 attempts (5 s check)", "", "| " + " | ".join(t.columns) + " |",
                  "|" + "---|" * len(t.columns)]
        lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    (OUT / "e2e_api_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{'PASS' if passed else 'FAIL'}: {OUT / 'e2e_api_check.md'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
