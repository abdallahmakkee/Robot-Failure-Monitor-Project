"""Task 05 (Christia): clean-machine reproduction check.

Run this on a laptop that has never had the project, after following ONLY the README:
    git clone https://github.com/abdallahmakkee/Robot-Failure-Monitor-Project
    cd Robot-Failure-Monitor-Project
    python -m venv .venv
    .venv\\Scripts\\activate.bat          (Windows Command Prompt; on macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python scripts/download_data.py
    python scripts/check_reproduction.py

It checks, step by step, and writes reports/reproduction/checklist.md with a PASS/FAIL line for each:
    1. Python version is 3.11 to 3.13 (requirements.txt says so)
    2. every package pinned in requirements.txt is installed at exactly that version
    3. the raw data files are present (simulator file, real-arm data and metadata)
    4. task 01 cleaning reruns and gives byte-identical cleaned lists (git shows no change)
    5. the unit tests pass (pytest)
    6. task 02 and task 03 smoke tests run end to end
    7. Docker is installed (needed later for the API, Abdallah's task 09)
Anything that fails is listed with the exact command and error, ready to send to Abdallah (Checklist 05).

Options:
    --skip-slow     skip steps 4 and 6 (a quick environment check only)
"""
from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "reproduction"
results: list[dict] = []


def record(step: str, passed: bool, detail: str, seconds: float = 0.0) -> None:
    results.append({"step": step, "passed": passed, "detail": detail.strip(), "seconds": round(seconds, 1)})
    print(f"[{'PASS' if passed else 'FAIL'}] {step}: {detail.strip().splitlines()[0] if detail.strip() else ''}")


def run(cmd: list[str], step: str, timeout: int = 3600) -> bool:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        record(step, False, f"`{' '.join(cmd)}` did not finish within {timeout} s", time.time() - t0)
        return False
    ok = p.returncode == 0
    tail = (p.stdout + p.stderr).strip().splitlines()[-15:]
    record(step, ok, f"`{' '.join(cmd)}` exit code {p.returncode}\n" + "\n".join(tail), time.time() - t0)
    return ok


def check_python() -> None:
    v = sys.version_info
    record("Python version", (3, 11) <= (v.major, v.minor) <= (3, 13),
           f"{platform.python_version()} on {platform.system()} {platform.release()} (needs 3.11 to 3.13)")


def check_packages() -> None:
    try:
        from packaging.requirements import Requirement      # comes with the pinned packages (matplotlib)
    except ImportError:
        record("Pinned package versions", False, "packaging is missing: run  pip install -r requirements.txt")
        return
    bad = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line:
            continue
        req = Requirement(line)
        if req.marker and not req.marker.evaluate():       # a pin for another Python version (torch)
            continue
        name, want = req.name, next(iter(req.specifier)).version
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            bad.append(f"{name}: not installed (want {want})")
            continue
        if have.split("+")[0] != want:                      # 2.5.1+cpu is 2.5.1 from PyTorch's CPU index
            bad.append(f"{name}: {have} installed, requirements.txt pins {want}")
    record("Pinned package versions", not bad, "all match requirements.txt" if not bad else "\n".join(bad))


def check_data() -> None:
    raw = ROOT / "data" / "raw"
    can = raw / "robomimic" / "v1.5" / "can" / "mg" / "low_dim_sparse_v15.hdf5"
    arm_data = list((raw / "armnetbench" / "data").rglob("*.parquet"))
    arm_meta = list((raw / "armnetbench" / "meta").rglob("*.parquet"))
    problems = []
    if not can.exists():
        problems.append(f"missing {can.relative_to(ROOT)}")
    elif can.stat().st_size < 1e9:
        problems.append(f"{can.name} is only {can.stat().st_size / 1e9:.2f} GB (expected about 1.1 GB): incomplete download?")
    if not arm_data:
        problems.append("no real-arm data files in data/raw/armnetbench/data/")
    if not arm_meta:
        problems.append("no real-arm metadata in data/raw/armnetbench/meta/")
    detail = (f"simulator file {can.stat().st_size / 1e9:.2f} GB, {len(arm_data)} real-arm data files, "
              f"{len(arm_meta)} metadata files") if not problems else "\n".join(problems)
    record("Raw data present", not problems, detail + ("\nFix: python scripts/download_data.py" if problems else ""))


def check_cleaning() -> None:
    if not run([sys.executable, "scripts/clean_eda.py"], "Task 01 cleaning reruns"):
        return
    if not shutil.which("git"):
        record("Cleaned lists identical to the repo", False, "git not found, cannot compare")
        return
    p = subprocess.run(["git", "status", "--porcelain", "data/processed"], cwd=ROOT, capture_output=True, text=True)
    changed = p.stdout.strip()
    record("Cleaned lists identical to the repo", not changed,
           "no differences" if not changed else f"these files changed after rerunning:\n{changed}\n"
           "Restore with: git checkout -- data/processed")


def check_docker() -> None:
    exe = shutil.which("docker")
    if not exe:
        record("Docker installed", False, "docker not found on PATH (install Docker Desktop; needed for the API)")
        return
    p = subprocess.run([exe, "--version"], capture_output=True, text=True)
    record("Docker installed", p.returncode == 0, p.stdout or p.stderr)


def write_report(total: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    n_fail = sum(not r["passed"] for r in results)
    lines = ["# Clean-machine reproduction check\n",
             f"Machine: {platform.node()}, {platform.system()} {platform.release()}, Python {platform.python_version()}",
             f"Date: {time.strftime('%Y-%m-%d %H:%M')}. Total time: {total / 60:.1f} min.",
             f"Result: **{len(results) - n_fail} of {len(results)} steps passed.**\n",
             "| Step | Result | Time (s) |", "|---|---|---|"]
    lines += [f"| {r['step']} | {'PASS' if r['passed'] else 'FAIL'} | {r['seconds']} |" for r in results]
    fails = [r for r in results if not r["passed"]]
    if fails:
        lines += ["\n## What broke (send to Abdallah)\n"]
        for r in fails:
            lines += [f"### {r['step']}\n", "```", r["detail"], "```\n"]
    (OUT / "checklist.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{len(results) - n_fail}/{len(results)} passed. Report: {OUT / 'checklist.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-slow", action="store_true", help="environment and data checks only")
    a = ap.parse_args()
    t0 = time.time()
    check_python()
    check_packages()
    check_data()
    if not a.skip_slow:
        check_cleaning()
    run([sys.executable, "-m", "pytest", "-q"], "Unit tests (pytest)")
    if not a.skip_slow:
        run([sys.executable, "scripts/task02_baselines.py", "--dataset", "robomimic", "--quick"], "Task 02 smoke test")
        run([sys.executable, "scripts/task03_adaptive.py", "--quick"], "Task 03 smoke test")
    check_docker()
    write_report(time.time() - t0)
    sys.exit(1 if any(not r["passed"] for r in results) else 0)
