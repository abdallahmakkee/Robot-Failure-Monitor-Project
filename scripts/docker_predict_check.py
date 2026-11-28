"""Docker check (item 09, Abdallah's request on the freeze-and-docker review): send real real-arm attempts to the
running API with POST /predict and confirm it gives the same answer as the frozen model run directly here.

Why: GET /health does not load the model. Only a prediction loads configs/frozen_model.json, checks the model file's
SHA-256, and runs the feature code, so only a prediction shows the container really serves the frozen model.

Steps (project environment, Docker Desktop running):
    docker build -t robot-monitor .
    docker run --rm -d -p 8000:8000 --name rfm robot-monitor
    python scripts/docker_predict_check.py                      (default: http://127.0.0.1:8000)
    docker stop rfm

Uses development attempts only (split == "dev"), never the lockbox. Pass = every attempt's risk and alarm from the
container equal the local frozen model's (risk within 1e-9), and the reply says the frozen model answered.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.build import load_prefix  # noqa: E402
from serving.monitor import load_monitor  # noqa: E402

N_ATTEMPTS, STEPS = 5, 100            # the frozen real-arm model checks once, at 5 s = 100 steps


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    a = ap.parse_args()

    split = pd.read_csv(ROOT / "data" / "splits" / "armnetbench_splits.csv")
    dev = set(split.loc[split.split == "dev", "episode_index"])
    ids, X, _ = load_prefix("armnetbench", "cheap", STEPS)
    rows = [i for i, e in enumerate(ids) if e in dev]
    pick = np.random.default_rng(0).choice(rows, N_ATTEMPTS, replace=False)

    local = load_monitor("armnetbench")
    ok = True
    for i in pick:
        R = X[i, :, :12]                  # what a caller sends: joint_pos0..5, joint_cmd0..5 (no tracking error)
        reply = post(f"{a.api}/predict", {"dataset": "armnetbench", "readings": R.tolist()})
        mine = [local.check(R, label) for label, s in local.check_steps.items() if len(R) >= s]
        same = (len(reply["checks"]) == len(mine) and len(mine) > 0 and all(
            abs(c["risk"] - m["risk"]) < 1e-9 and c["alarm"] == m["alarm"] for c, m in zip(reply["checks"], mine)))
        ok &= same
        c = reply["checks"][0] if reply["checks"] else {}
        print(f"episode {ids[i]}: container risk {c.get('risk', float('nan')):.6f} alarm {c.get('alarm')} "
              f"probability {c.get('probability', float('nan')):.3f} | local risk {mine[0]['risk']:.6f} "
              f"-> {'same' if same else 'DIFFERENT'}")
    # /health only knows the model after a prediction has loaded it, so ask now
    health = json.loads(urllib.request.urlopen(f"{a.api}/health", timeout=30).read())["datasets"]["armnetbench"]
    frozen = health.get("frozen")
    print(f"\n/health after the predictions: model {health.get('model')}, frozen {frozen}, "
          f"check_steps {health.get('check_steps')}")
    print("PASS: the container serves the frozen real-arm model" if ok and frozen else
          "FAIL: see the lines above")
    sys.exit(0 if ok and frozen else 1)


if __name__ == "__main__":
    main()
