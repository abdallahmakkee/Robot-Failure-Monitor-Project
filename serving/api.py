"""Failure-monitor API (Checklist task 05, stub; Docker comes in task 09).

Start it (project folder, virtual environment active, after  python serving/monitor.py  once):
    uvicorn serving.api:app --port 8000
Then open http://127.0.0.1:8000/docs to try every endpoint in the browser.

Endpoints
    GET  /health                   status, and for each dataset: the inputs to send per step, check times, model
    POST /session                  start an attempt: {"dataset": "armnetbench" | "robomimic"} -> {"session_id": ...}
                                   optional "monitor": "default" (the model below), or for the simulator's
                                   stop-and-retry loop (task 05) "rule_R11" or "M2_rf_full"
                                   (serving/loop_monitors.py), checked at step 45 only
    POST /session/{id}/step        send ONE step (20 Hz): {"readings": [...]} in the order given by /health.
                                   When a check time is reached the risk is computed; the reply always carries the
                                   latest check and whether an alarm has fired so far in this attempt.
    GET  /session/{id}             what the session has seen so far (every check result)
    DELETE /session/{id}           end the attempt
    POST /predict                  a whole prefix at once: {"dataset": ..., "readings": [[...], [...], ...]}
                                   -> the result at every check time the prefix reaches

Inputs per step
    armnetbench (real SO-101 arm): joint_pos0..5 then joint_cmd0..5 (12 numbers)
    robomimic   (simulated Panda): eef_pos(3), gripper_qpos(2), joint_pos(7), joint_vel(7), action(7) (26 numbers)
                with monitor "M2_rf_full": the same 26, then the can's position(3), can-to-gripper offset(3) and its
                distance(1) (33 numbers). POST /session lists the inputs of the chosen monitor.

Model served: the selection memo's frozen model when configs/frozen_model.json has it (real arm: M3_gbt_grip,
checked once at 5 s, reply also carries its calibrated "probability"); otherwise the task 05 placeholder built by
serving/monitor.py (checked at every time in CHECKS). /health and POST /session say which one ("frozen").

Sessions live in memory (one process); that is enough for the dashboard and Rasha's closed loop.
"""
from __future__ import annotations

import uuid
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from serving.monitor import CHECKS, HZ, INPUTS, TIME_UNIT, Monitor, load_monitor

Dataset = Literal["armnetbench", "robomimic"]
app = FastAPI(title="Robot failure monitor", version="0.1.0",
              description="Early failure warnings for robot pick-and-place from cheap joint sensors.")

MONITORS: dict[str, Monitor] = {}      # loaded on first use; tests put small stand-in monitors here
LOOP_MONITORS: dict[str, object] = {}  # task 05: frozen M2_rf and rule R11 for the simulator (serving/loop_monitors.py)
MonitorName = Literal["default", "rule_R11", "M2_rf_full"]
SESSIONS: dict[str, dict] = {}


def get_monitor(dataset: str, name: str = "default") -> Monitor:
    if name != "default":
        if dataset != "robomimic":
            raise HTTPException(422, f"monitor {name!r} exists for the simulator (robomimic) only")
        if name not in LOOP_MONITORS:
            from serving.loop_monitors import load
            try:
                LOOP_MONITORS[name] = load(name)
            except (FileNotFoundError, RuntimeError) as e:      # not built, or not the frozen file
                raise HTTPException(503, str(e)) from e
        return LOOP_MONITORS[name]
    if dataset not in MONITORS:
        try:
            MONITORS[dataset] = load_monitor(dataset)
        except FileNotFoundError as e:
            raise HTTPException(503, str(e)) from e
    return MONITORS[dataset]


class NewSession(BaseModel):
    dataset: Dataset = "armnetbench"
    note: str | None = Field(None, description="free text, e.g. robot or task name")
    monitor: MonitorName = "default"


class Step(BaseModel):
    readings: list[float]


class Prefix(BaseModel):
    dataset: Dataset = "armnetbench"
    readings: list[list[float]]


def _inputs(dataset: str, name: str = "default") -> list[str]:
    """The readings per step, in order: the dataset's own, unless the chosen monitor needs more (M2_rf_full)."""
    return list(getattr(get_monitor(dataset, name), "inputs", INPUTS[dataset])) if name != "default" else INPUTS[dataset]


def _check_row(dataset: str, row: list[float], name: str = "default") -> None:
    inputs = _inputs(dataset, name)
    if len(row) != len(inputs):
        raise HTTPException(422, f"{dataset} needs {len(inputs)} readings per step "
                                 f"({', '.join(inputs)}), got {len(row)}")
    if not np.isfinite(row).all():
        raise HTTPException(422, "readings must be finite numbers")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "hz": HZ,
            "datasets": {ds: {"inputs": INPUTS[ds], "unit": TIME_UNIT[ds],
                              "check_times": list(MONITORS[ds].check_steps if ds in MONITORS else CHECKS[ds]),
                              "check_steps": list((MONITORS[ds].check_steps if ds in MONITORS else CHECKS[ds]).values()),
                              "model": MONITORS[ds].info.get("model") if ds in MONITORS else "not loaded yet",
                              "frozen": bool(MONITORS[ds].info.get("frozen")) if ds in MONITORS else None}
                         for ds in CHECKS}}


@app.post("/session")
def new_session(body: NewSession) -> dict:
    m = get_monitor(body.dataset, body.monitor)     # fail now, not at the first check, if no model is built
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = {"dataset": body.dataset, "note": body.note, "monitor": body.monitor, "rows": [], "checks": [],
                     "alarm": False}
    return {"session_id": sid, "dataset": body.dataset, "monitor": body.monitor,
            "inputs": _inputs(body.dataset, body.monitor),
            "check_steps": list(m.check_steps.values()), "model": m.info.get("model"),
            "frozen": bool(m.info.get("frozen"))}


def _session(sid: str) -> dict:
    if sid not in SESSIONS:
        raise HTTPException(404, f"unknown session {sid}")
    return SESSIONS[sid]


@app.post("/session/{sid}/step")
def step(sid: str, body: Step) -> dict:
    s = _session(sid)
    _check_row(s["dataset"], body.readings, s.get("monitor", "default"))
    s["rows"].append(body.readings)
    n = len(s["rows"])
    checked = None
    m = get_monitor(s["dataset"], s.get("monitor", "default"))
    for label, steps in m.check_steps.items():
        if steps == n:
            checked = m.check(np.array(s["rows"]), label)
            s["checks"].append(checked)
            s["alarm"] = s["alarm"] or checked["alarm"]
    return {"step": n, "time_s": n / HZ, "checked_now": checked is not None,
            "latest_check": s["checks"][-1] if s["checks"] else None, "alarm": s["alarm"],
            "first_alarm": next((c for c in s["checks"] if c["alarm"]), None)}


@app.get("/session/{sid}")
def session_info(sid: str) -> dict:
    s = _session(sid)
    return {"dataset": s["dataset"], "note": s["note"], "steps": len(s["rows"]), "checks": s["checks"],
            "alarm": s["alarm"]}


@app.delete("/session/{sid}")
def end_session(sid: str) -> dict:
    s = SESSIONS.pop(sid, None)
    if s is None:
        raise HTTPException(404, f"unknown session {sid}")
    return {"ended": sid, "steps": len(s["rows"]), "alarm": s["alarm"]}


@app.post("/predict")
def predict(body: Prefix) -> dict:
    for row in body.readings:
        _check_row(body.dataset, row)
    m, R = get_monitor(body.dataset), np.array(body.readings, dtype=float)
    checks = [m.check(R, label) for label, steps in m.check_steps.items() if len(R) >= steps]
    return {"dataset": body.dataset, "steps": len(R), "checks": checks, "alarm": any(c["alarm"] for c in checks),
            "note": None if checks else f"no check yet: the first one needs {min(m.check_steps.values())} steps"}
