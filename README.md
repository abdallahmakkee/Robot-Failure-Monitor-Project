# Early failure warnings for robot pick-and-place

A monitor that warns, a few seconds into a robot pick-and-place attempt, that it is going to fail, and tests whether ML beats simple rules on a real robot arm (ArmNetBench) and in simulation (RoboMimic Can).

## Setup
1. Python 3.11 or newer: `python -m venv .venv`, activate it (`.venv\Scripts\Activate.ps1` on Windows), then `pip install -r requirements.txt`
2. Data: `python scripts/download_data.py` (add `--videos` for the 25 demo videos, 2.9 GB). Files go to `data/raw/` and are never committed.

## Team
Abdallah, Christia, Rasha. Plan and checklist: https://claude.ai/artifact/FKC1vh93dHNzqLzd8ssw7R