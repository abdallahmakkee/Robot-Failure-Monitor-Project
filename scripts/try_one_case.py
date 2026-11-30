"""Run real-arm attempts through the failure-monitor API and check the answers. No dataset and no server needed.

    python scripts/try_one_case.py                  all 8 cases in examples/real_arm_cases.json, through the API in-process
    python scripts/try_one_case.py --case 170       one case (episode number)
    python scripts/try_one_case.py --dropout        also: a sensor dropout in the middle of every attempt
    python scripts/try_one_case.py --url http://127.0.0.1:8000     the same against a running server or Docker

Each attempt is streamed step by step, 20 readings per second, the way a robot controller would call the API
(POST /session, then POST /session/{id}/step for every step). The API checks once at 5 s with the frozen model
(M3_gbt_grip). The script compares the API's risk and alarm with the expected answer recorded in the lockbox run, and
shows what the simple rule R1 said for the same attempt. The cases are lockbox attempts: robots the model never saw.

--dropout: at step 50 one joint reading is lost (sent as null, since JSON has no NaN), as when a sensor message drops.
Expected behaviour: the API refuses that step (HTTP 422, naming the bad reading: "readings, 2: Input should be a valid
number"; a NaN sent another way gets "readings must be finite numbers") and stores nothing, the session stays usable, and the
controller sends its last good reading instead (hold last value). The script checks the refusal, that the 5 s check
still happens on time, and reports how much the risk moved and whether the alarm decision changed.

Exit code 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = ROOT / "examples" / "real_arm_cases.json"
DROP_AT, DROP_JOINT = 50, 2


class Client:
    """The same calls in-process (FastAPI's test client) or over HTTP to a running server."""

    def __init__(self, url: str | None):
        if url:
            import requests
            self.http, self.base = requests, url.rstrip("/")
        else:
            from fastapi.testclient import TestClient
            from serving.api import app
            self.http, self.base = TestClient(app), ""

    def call(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        r = self.http.request(method, self.base + path, json=body)
        return r.status_code, r.json()


def run(c: Client, readings: list, dropout: bool) -> dict:
    code, s = c.call("POST", "/session", {"dataset": "armnetbench", "note": "try_one_case"})
    assert code == 200, s
    sid, last, refused, check = s["session_id"], None, None, None
    for i, row in enumerate(readings):
        if dropout and i == DROP_AT:
            bad = list(row)
            bad[DROP_JOINT] = float("nan")
            code, r = c.call("POST", f"/session/{sid}/step", {"readings": [None if np.isnan(v) else v for v in bad]})
            stored = c.call("GET", f"/session/{sid}")[1]["steps"]
            refused = (code, r.get("detail"), stored == i)    # nothing stored: still i steps
            row = last                                    # controller holds the last good reading
        code, r = c.call("POST", f"/session/{sid}/step", {"readings": row})
        assert code == 200, r
        last = row
        if r["checked_now"]:
            check = dict(r["latest_check"], step=r["step"])
    c.call("DELETE", f"/session/{sid}")
    return {"check": check, "refused": refused, "model": s.get("model"), "frozen": s.get("frozen")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="a running API (default: in-process, no server needed)")
    ap.add_argument("--case", type=int, help="episode number of one case")
    ap.add_argument("--dropout", action="store_true", help="also test a sensor dropout at step 50")
    a = ap.parse_args()
    data = json.loads(CASES.read_text(encoding="utf-8"))
    cases = [x for x in data["cases"] if a.case is None or x["episode"] == a.case]
    if not cases:
        sys.exit(f"no case with episode {a.case}; choose from {[x['episode'] for x in data['cases']]}")
    c = Client(a.url)
    ok_all = True
    print(f"{'case':<36} {'episode':>7} {'true':<9} {'ML risk (expected)':>20} {'ML alarm':>8} {'R1 alarm':>8}  result")
    for x in cases:
        e = x["expected"]
        r = run(c, x["readings"], dropout=False)
        ch = r["check"]
        ok = (ch is not None and ch["step"] == 100 and abs(ch["risk"] - e["ml_risk"]) < 1e-6
              and ch["alarm"] == e["ml_alarm"] and r["frozen"])
        ok_all &= ok
        print(f"{x['case']:<36} {x['episode']:>7} {x['true_outcome']:<9} "
              f"{ch['risk']:>8.3f} ({e['ml_risk']:.3f}) {'ALARM' if ch['alarm'] else '-':>8} "
              f"{'ALARM' if e['r1_alarm'] else '-':>8}  {'PASS' if ok else 'FAIL'}")
    print(f"\nModel served: {r['model']} (frozen: {r['frozen']}), one check at 5 s, alarm when risk > "
          f"{cases[0]['expected']['ml_threshold']:.3f}. True outcome: did the attempt fail in the end.")
    if a.dropout:
        print(f"\nSensor dropout: joint_pos{DROP_JOINT} lost at step {DROP_AT} (2.5 s), controller holds the last value")
        print(f"{'case':<36} {'refused':>8} {'check at':>8} {'risk clean':>10} {'with dropout':>12} {'alarm same':>10}  result")
        for x in cases:
            e = x["expected"]
            r = run(c, x["readings"], dropout=True)
            ch, (code, detail, nothing_stored) = r["check"], r["refused"]
            same = ch["alarm"] == e["ml_alarm"]
            says_why = f"'readings', {DROP_JOINT}" in str(detail) or "finite" in str(detail)   # names the bad reading
            ok = code == 422 and says_why and nothing_stored and ch is not None and ch["step"] == 100
            ok_all &= ok
            print(f"{x['case']:<36} {code:>8} {ch['time_s']:>7.1f}s {e['ml_risk']:>10.3f} {ch['risk']:>12.3f} "
                  f"{'yes' if same else 'NO':>10}  {'PASS' if ok else 'FAIL'}")
        print("PASS = the bad step was refused with a reason, nothing was stored, and the 5 s check still came on time.")
    print("\nAll checks passed." if ok_all else "\nSOME CHECKS FAILED.")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
