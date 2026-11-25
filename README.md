# Early failure warnings for robot pick-and-place

A monitor that warns, a few seconds into a robot pick-and-place attempt, that the attempt is going to fail,
early enough for the robot to stop and retry. It reads the robot's own sensors (joint positions, speeds,
gripper, commands) and asks for object tracking (a camera) only when it is unsure. We test whether machine
learning beats the simple rules a robot engineer would use today, on a real robot arm (ArmNetBench, SO-101)
and in simulation (RoboMimic Can), always on robot controllers the monitor has never seen.

EECE 490, Fall 2026-27, Path A (application-oriented ML system). Team: Abdallah Makke, Christia Daoud, Rasha Massoud.

> **Status:** results are filled in after the lockbox is opened on Dec 1. Sections marked *TODO* are not final.

## Results

*TODO (after Dec 1):* headline table from `reports/task02/combined_*.md` and the lockbox run, the adaptive-monitor
decision from `reports/task03/decision_robomimic_t45.md`, the deployment-bar verdict, and the closed-loop result.

## What is in the repository

| Folder | Contents |
|---|---|
| `configs/` | Frozen settings: cost weights and deployment bar (`costs_and_bar.json`), imperfect-sensor settings, demo video list |
| `data/processed/` | Cleaned attempt lists from task 01 (raw data is downloaded, never committed) |
| `data/splits/` | Frozen train / development / lockbox splits |
| `features/` | Shared feature module: summaries of the first T seconds of an attempt |
| `evaluation/` | Cost model and deployment bar (`costs.py`), imperfect-sensor wrapper |
| `experiments/` | `analysis_plan.md`: every experiment, written before it was run |
| `scripts/` | Download, cleaning and EDA, model training, adaptive monitor, reproduction check |
| `sim/` | Simulator (robosuite 1.5.1), replay script and our own robot policy (runs in WSL) |
| `serving/` | FastAPI service and Docker image |
| `reports/` | Figures and tables produced by the scripts (never typed by hand) |
| `tests/` | Unit and leakage tests |

## Setup

Requires Python 3.11 to 3.13 and Git. Docker Desktop is needed only for the API.

Windows (Command Prompt):
```
git clone https://github.com/abdallahmakkee/Robot-Failure-Monitor-Project
cd Robot-Failure-Monitor-Project
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```
In PowerShell, activate with `.venv\Scripts\Activate.ps1` instead. On macOS or Linux, use `source .venv/bin/activate`.

Download the data (about 1.5 GB; finished files are skipped and broken ones resume):
```
python scripts/download_data.py
```
Add `--videos` for the 25 real-arm demo videos used by the dashboard (2.9 GB). Files go to `data/raw/`.

## Reproducing the results

Run from the project folder with the virtual environment active, in this order:

| Step | Command | Output | Time |
|---|---|---|---|
| 1. Clean the data and EDA | `python scripts/clean_eda.py` | `data/processed/`, `reports/eda/` | minutes |
| 2. Problem numbers | `python scripts/problem_numbers.py` | `reports/problem/` | minutes |
| 3. Logistic regression and random forest | `python scripts/task02_baselines.py --dataset all` | `reports/task02/`, `reports/predictions/` | 2 to 4 h |
| 4. *TODO* gradient-boosted trees, rules, one-class and sequence models | *Abdallah and Rasha add their commands* | `reports/predictions/` | |
| 5. One table with every model and rule | `python scripts/task02_baselines.py --merge` | `reports/task02/combined_*.md` | seconds |
| 6. Adaptive monitor and cost curves | `python scripts/task03_adaptive.py --times 15 30 45 60` | `reports/task03/` | about 1 h |
| 7. *TODO* closed loop in the simulator, API and dashboard | *Abdallah and Rasha add their commands* | | |
| 8. Check a fresh machine reproduces everything | `python scripts/check_reproduction.py` | `reports/reproduction/checklist.md` | 1 to 2 h |

Add `--quick` to steps 3 and 6 for a few-minute smoke test. Every script prints where it wrote its results.

## Data

| | RoboMimic Can MG (simulator) | ArmNetBench v0.1 (real arm) |
|---|---|---|
| Robot | Simulated Franka arm picking up a can | Real low-cost SO-101 arm, 8 tasks |
| Attempts | 3,900: 13 snapshots of one learning policy, 300 each | 2,499 recorded; 2,047 kept after removing 400 human demonstrations and 52 "suboptimal" attempts |
| Used here | Checkpoints 7 to 12 (0 to 6 almost never succeed) | All 7 robot policies |
| Sensors | Robot state and the can's position (stands in for a camera) | 6 joint positions and 6 joint commands at 20 Hz; no object position |
| Role | The only data with object position: tests whether tracking is worth its cost | The headline real-life result |

The simulator data were recorded by the RoboMimic authors. No new simulator data is used for training or for
the offline tests. The live simulator is used only to run the frozen monitor in the closed-loop stop-and-retry test.

## How we test (and what we do against leakage)

- **Unseen policies only.** Every result comes from a robot policy (real arm) or checkpoint (simulator) that the
  model never trained on. A random split is shown once on purpose, to show how much it overstates results.
- **Lockbox.** Simulator checkpoints 8 and 11 plus 20% of the other development checkpoints, and 2 whole real-arm
  policies, are locked away and opened once on Dec 1, after the model and threshold are frozen.
- **Fixed early prefixes.** On the real arm, failed attempts run much longer than successful ones, so the length
  alone gives the answer away. Models see only the first T seconds (2, 4, 5, 6 or 8 s on the real arm; 0.75 to 3 s
  in the simulator), and attempts that already ended before T are dropped at that time.
- **Nested cross-validation.** Hyperparameters, alarm thresholds and calibration are chosen on validation folds
  inside the training data, never on the test fold. Every model gets the same tuning budget (30 trials).
- **No SMOTE.** Class balance is handled by thresholds set on validation data, class weights, or undersampling, compared directly.
- **Known data quirks.** Step 0 of the simulator's can-to-gripper pose is junk in every attempt and is skipped.
  The real-arm "Push the Displayport cable" task has no successes, so it gets no per-task threshold or false-alarm rate.
- **Metrics that match the job.** The headline is the share of failures caught at a fixed false-alarm rate
  (10% on the real arm at 5 s, 5% in the simulator at 2.25 s), with false alarms per hour in a reference cell
  (300 attempts per hour, 5% failures) and 95% bootstrap intervals. Accuracy is not used: always predicting
  "failure" scores 75% on the real arm.

## Limitations

*TODO (after Dec 1):* fill in from the results. Known in advance: the real-arm policies are partly trained, so they fail
far more often than a factory cell would; the real arm has no object position, so the camera question is answered
in simulation only; the closed-loop test uses a policy we trained ourselves.

## Who did what

| Person | Parts |
|---|---|
| Abdallah | Repository and environment, simulator and our robot policy, splits and data card, shared features, gradient-boosted trees, real-arm evaluation, API and Docker, lockbox run |
| Christia | Data cleaning and EDA, logistic regression and random forest, comparison table, adaptive monitor and cost curves, model selection, clean-machine reproduction, README and report |
| Rasha | Problem evidence and deployment bar, imperfect-sensor wrapper, non-ML rules, one-class and sequence models, stop-and-retry loop, label checks, dashboard |

Plan and checklist: https://claude.ai/artifact/FKC1vh93dHNzqLzd8ssw7R
