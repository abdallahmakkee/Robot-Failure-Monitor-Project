# Early failure warnings for robot pick-and-place

A monitor that warns, a few seconds into a robot pick-and-place attempt, that the attempt is going to fail,
early enough for the robot to stop and retry instead of running on until an operator has to clear the cell.
It reads the robot's own sensors (joint positions, speeds, gripper, commands) and asks for object tracking (a
camera) only when it is unsure. We test whether machine learning beats the rules a robot engineer would use
today, on a real robot arm (ArmNetBench, SO-101) and in simulation (RoboMimic Can), always on robot controllers
the monitor has never seen.

EECE 490, Fall 2026-27, Path A (application-oriented ML system). Team: Abdallah Makke, Christia Daoud, Rasha Massoud.

> **Status:** the lockbox was opened once on Nov 30 (moved from Dec 1 by a dated plan note) and its results are in
> section 6 (`reports/lockbox/RESULT.md`). Section 6 also lists the development results.

## Start here (for reviewers)

**Who has the problem and what this lets them do.** A robot cell operator today only learns that a pick-and-place
attempt failed when it is over: the doomed attempt keeps running (a median 19 s more on the real arm) and then the cell
is reset by hand. This monitor reads the robot's own joint sensors and, 5 s into the attempt, warns that it is likely
to fail, so the operator (or the cell) can stop and retry early. The current practice it is compared with is the best
hand-written rule a robot engineer would use (R1: "the gripper closed fully, so it holds nothing").

![The dashboard on two real-arm attempts: a failure alarmed at 5 s, then a success with no alarm](reports/figures/dashboard_two_attempts.gif)

*The dashboard replaying two real-arm attempts at 1.5x speed, both called correctly (full video:
[`dashboard_two_attempts.mp4`](reports/figures/dashboard_two_attempts.mp4)). Episode 32
(robot policy ACT) fails: the ML monitor's risk crosses its threshold and it alarms at 5 s. Episode 228 (pi0.5)
succeeds: the risk stays below the threshold and there is no alarm. The risk shown is each attempt's held-out score
(its robot was left out of training). The headline numbers on robots the model never saw are in section 6.*

**1. Try it (2 minutes, no dataset, no server).** After `pip install -r requirements.txt`:
```
python scripts/try_one_case.py --dropout
```
It streams 8 real-arm attempts step by step through the API, as a robot controller would, and checks every answer.
The attempts are from the lockbox: 2 robot policies the model never saw. They were picked by a fixed rule (per policy,
the first attempt of each outcome), so they include the model's mistakes. Expected output, also in
`examples/real_arm_cases.json`:

| Attempt (episode) | True outcome | ML risk at 5 s (alarm if > 0.598) | ML | Rule R1 |
|---|---|---|---|---|
| grootn1.7 (170) | failed | 0.621 | **alarm** | no alarm |
| grootn1.7 (176) | failed | 0.418 | no alarm (missed) | no alarm |
| grootn1.7 (165) | succeeded | 0.427 | no alarm | no alarm |
| grootn1.7 (171) | succeeded | 0.645 | false alarm | no alarm |
| molmoact2 (115) | failed | 0.649 | **alarm** | alarm |
| molmoact2 (105) | failed | 0.543 | no alarm (missed) | no alarm |
| molmoact2 (107) | succeeded | 0.531 | no alarm | no alarm |
| molmoact2 (1051) | succeeded | 0.605 | false alarm | no alarm |

`--dropout` repeats each attempt with one joint reading lost at 2.5 s (a dropped sensor message): the API refuses that
step with HTTP 422 naming the bad reading, stores nothing, and the controller resends its last good reading. Every
attempt still gets its check at 5 s, the risk moves by at most 0.015 and no alarm decision changes. The same
checks run in `python -m pytest tests/test_api.py`. Against a running server or Docker: add `--url http://127.0.0.1:8000`
(section 10).

**2. The evidence behind the main claim.** On the 2 unseen real-arm policies (700 attempts, opened once, Nov 30) the ML
monitor catches **48.9%** of failures at 5 s against the best rule's **33.5%**: +15.4 points (95% CI +11.0 to +20.2),
with more false alarms (11.7% against 6.5% of successes). Files: `reports/lockbox/RESULT.md` (all four lockbox
experiments), `reports/lockbox/scores.csv` (every attempt's score), `reports/lockbox/OPENED.json` (the one opening),
`experiments/analysis_plan.md` (written before any result). The acceptance condition (deployment bar, section 2) is
**not** met: 33 false alarms per hour against 6 allowed, so the recommendation is a warning that an operator confirms,
not an automatic abort (section 9).

**3. A difficult case.** Two of the five development robots are where the monitor struggles: on Diffusion it raises 32%
false alarms and on SmolVLA it catches only 28% of failures. Cause found, fix tested and the remaining gap measured in
`reports/e25/RESULT.md` (section 7).

**4. Check a result independently.** `python scripts/download_data.py`, then
`python scripts/task07_gbt.py --dataset armnetbench --gripper` (about 25 min) rebuilds the development headline: the
model's held-out scores (`reports/task07/grip/armnetbench_M3_gbt_grip.csv`) and 45.8% of failures caught at 5 s against
R1's 40.2% (+5.6 points). The run is seeded, so the scores come back equal to the saved file to 1e-9
(`scripts/e25_robot_gaps.py` checks exactly this). `python scripts/lockbox_run.py` runs the full lockbox pipeline on
development data (dry run, about 2 min; two team members got identical results). A clean-machine check of the whole
setup: `reports/reproduction/checklist.md`.

**Contents:** [Problem](#1-the-problem) · [What good enough means](#2-what-good-enough-means) ·
[Baselines and models](#3-baselines-and-ml-approach) · [Constraints](#4-real-world-constraints) ·
[How we test](#5-how-we-test-and-what-we-do-against-leakage) · [Results](#6-results) ·
[Errors](#7-error-analysis-and-failure-cases) · [Responsible ML](#8-responsible-ml) ·
[Recommendation](#9-recommendation-and-when-not-to-use-it) · [Using the system](#10-using-the-system) ·
[Setup](#11-setup) · [Reproducing](#12-reproducing-the-results) · [Repository](#13-repository-structure) ·
[Data](#14-data) · [Who did what](#15-who-did-what) · [Sources](#16-sources)

## 1. The problem

| | |
|---|---|
| **Real-world problem** | Robot pick-and-place cells fail some grasps: the part slips, is never lifted, or is dropped. Good research grasping systems still fail 4-5% of picks; harder objects or weaker policies fail about 1 in 5 (Dex-Net 4.0, QT-Opt). |
| **How it is handled today** | Nobody notices until the attempt has failed. The doomed attempt keeps running (a median 19 s after the 5 s mark on the real arm), then an operator clears and resets the cell (typically a minute or two). |
| **Decision augmented** | Early in each attempt: keep going, or abort and retry now. Optionally, whether this attempt is worth turning on object tracking. |
| **User** | The cell operator, who receives the alarm with a suggested action, and the integrator who sets the alarm threshold for the cell. |
| **Cost** | A missed failure costs about 109 s of cell time (19 s running + 90 s reset); a false alarm costs about 11 s (one success cycle lost). So a missed failure costs about 10 false alarms. |
| **Why ML might help** | Simple rules (timeouts, "gripper not closed in time", "arm not rising") each read one signal. A failing grasp can show up as a pattern across many joints, speeds and commands at once, which a learned model can combine. Whether that is worth the added complexity is the question this project answers, against the strongest rule we can build. |

**One real attempt, today and with the monitor** (lockbox attempt 170, a robot the model never saw; the cost figures are the project's cost
model, `configs/costs_and_bar.json`):
- *Today:* the robot misses the ring and keeps going. Nothing in the cell flags it, so the attempt runs to its end at
  about 22 s, some 17 s after the monitor's check time, and then an operator clears and resets the cell (90 s). About 107 s
  of cell time are lost on this one attempt. The rule R1 did not flag it at 5 s either.
- *With the monitor:* at 5 s the API returns risk 0.62, above the 0.598 threshold, so the operator gets an alarm with a
  suggested stop-and-retry. Stopping takes about 1.9 s (measured in the stop-and-retry runs), so most of those 107 s
  are saved if the retry succeeds. The price is false alarms: in 700 unseen attempts, 11.7% of successes were also
  flagged, about 11 s lost each.
- *How often it matters:* in the reference cell (300 attempts per hour, 5% failures) that is 15 failed attempts and
  about 27 minutes of lost cell time per hour without a monitor (15 x 109 s).

Full evidence with sources: `reports/problem/problem_evidence.md`.

## 2. What "good enough" means

- **Headline metric: failures caught at a fixed false-alarm rate.** A monitor that cries wolf gets switched off, so
  the false-alarm rate is fixed first (10% on the real arm at 5 s, 5% in the simulator at 2.25 s) and we measure how
  many failures are caught. Accuracy is not used: always predicting "failure" scores 75% on the real arm.
- **False alarms per hour** in a reference cell (300 attempts per hour, 5% failures), because that is what an operator feels.
- **Deployment bar** (fixed Nov 24, before any model was scored): the monitor is worth deploying if it prevents at least
  12 resets per 8-hour shift with at most 6 false alarms per hour (the EEMUA 191 "very likely acceptable" alarm rate).
  That means catching at least 10% of failures at no more than 2.1% false alarms. At the bar the monitor saves about
  21.8 minutes of cell time per shift and loses about 8.8 to false alarms; break-even is about 5 resets, so 12 leaves a
  margin. A clear pass needs both intervals inside the bar, not only the point estimates.
- **Cost score:** 10 per missed failure, 1 per false alarm, 0.2 per tracking request, reported as the share of the
  no-monitor cost removed at 5%, 10% and 20% failure rates, with a sensitivity grid (missed-failure weight 3 to 50).
- All settings live in `configs/costs_and_bar.json`; every result has a 95% bootstrap interval (1,000 resamples by attempt).

## 3. Baselines and ML approach

**Non-ML baselines:** thirteen checks an engineer could deploy today, plus a small learned rule: timeout (R0), gripper
fully shut (R1), gripper not closed in time (R2), arm not rising (R3), arm stalled (R4), gripper far from the can (R5),
can not lifted (R6), task-progress schedule (R7), any-of vote (R8), rule-based escalation to tracking (R9), tracking error
(R10, real arm only), command jitter (R11), distance to the nearest successful attempt (S1), and a depth 2-3 decision tree
(T1). R5, R6, R7 and R9 need the can's position, so they run in the simulator only. Each rule's definition was written
before tuning, and rules are tuned on training folds only. On the real arm, rules get a threshold per task while ML gets
no task input, so the comparison favours the rules. We always report the best rule, never the average one. It is chosen on
validation detection: R1 on the real arm, R11 in the simulator with cheap sensors and R5 with full sensors. The timeout
catches nothing at the early checks, because no attempt is late yet; it is the realistic alternative in the closed loop.
On a task the rule has not seen (E19), R1 at 5 s catches 29% with 22% false alarms, against 40% with 10% when the task's
own thresholds are known. Details: `models/RULES.md`, `reports/rules/summary.md`.

**ML ladder**, each step compared with the one below under the same 30-trial tuning budget:

| | Model | Question it answers |
|---|---|---|
| M1 | Logistic regression | Is a linear combination of summaries enough? |
| M2 | Random forest | Do non-linear interactions help? |
| M3 | Gradient-boosted trees | Is the strongest tabular model needed? |
| M4 | One-class model | Does learning only "normal" attempts generalise better to new robots? |
| M5 | GRU / 1D-CNN on the raw prefix | Does the order of the steps add anything? |

**M4 and M5.** M4 learns from successes only (isolation forest, nearest successes or Mahalanobis distance, chosen by the
search); training failures only choose its settings and thresholds. M5 reads the raw first T seconds step by step (1D-CNN
or GRU), with class balance as one of its searched settings. Both get the same folds, prediction times, 30 trials,
thresholds and calibration as M1 and M2 (`models/M4_M5.md`).

Every model is trained twice: on cheap sensors only, and on cheap sensors plus object state (simulator only).

**Adaptive monitor** (simulator): start from the cheap-sensor risk and request object tracking only for some
attempts. A5 tracks where the expected cost saved is highest; A1 tracks where the risk is closest to the alarm
threshold; A3 tracks at random (control). All three are compared at the same tracking budget.

**Model choice** follows rules written down before any result (`scripts/select_and_freeze.py`): the simplest model that
statistically matches the best one is chosen, and if it does not beat the best rule, we recommend the rule.

## 4. Real-world constraints

**Approved operating constraint: false alarms per hour.** A monitor that alarms too often is ignored or switched off,
so the false-alarm rate is fixed first and capped by the deployment bar (at most 6 false alarms per hour, section 2).
The constraints below were set with the topic, approved on Nov 24.

**What the lockbox measured under it.** At the headline threshold (10% of successes) the frozen model raises 33 false
alarms per hour in the reference cell (300 attempts per hour, 5% failures), so it fails the bar there (E18). Using the
observed trade-off (`reports/lockbox/operating_envelope.md`, the same cell model as E18 applied to the lockbox rates,
point estimates):
- **Where it stays useful.** With its stricter 5%-target threshold (24.7% of failures caught, 3.2% false alarms) it
  meets the bar in cells of about 45 to 180 attempts per hour when 10-20% of attempts fail. At the headline threshold it
  meets it only in slow cells (20-60 per hour) with 20% failures. It never meets it in the reference cell.
- **Where the rule is the better choice.** In the same cells the rule R1 at its own headline threshold meets the bar as
  often or more (for example 90 attempts per hour at 5% failures, where the ML model does not), because it alarms less.
  If the bar is the deciding criterion, keep the rule. The ML monitor's advantage is catching more failures (+15.4
  points) where an operator confirms each alarm.

| Constraint | How it is tested |
|---|---|
| **False-negative vs false-positive cost** | Fixed false-alarm operating points, the cost model and the deployment bar (section 2) |
| **Distribution shift: a robot policy the monitor has never seen** | Every result is on unseen policies or checkpoints; the lockbox holds 2 whole real-arm policies and 2 simulator checkpoints |
| **Costly or missing inputs: the camera** | The adaptive monitor uses object tracking only when unsure; cost curve of detection against tracking share |
| **Imperfect sensors** | Object state with noise, 100-300 ms delay and dropped frames (`evaluation/imperfect_sensors.py`) |
| **Latency** | Prediction time per step inside the Docker API on a laptop CPU must stay under 10 ms (20 Hz control loop) |

## 5. How we test (and what we do against leakage)

- **Unseen policies only.** Every result comes from a robot policy (real arm) or checkpoint (simulator) the model never
  trained on. A random split is shown once on purpose (E5, `reports/e5/`): the same logistic regression, nothing tuned,
  scored with a random split and with one policy held out. The random split always looks better. At the headline times
  the ROC-AUC is 0.88 against 0.83 on Can with cheap sensors (+0.05), 0.88 against 0.85 with full sensors (+0.03), and
  0.81 against 0.73 on the real arm (+0.08); every gap is above zero (paired DeLong). The gap is largest at the earliest
  times (about +0.15 at 0.75 s on Can and 2 s on the real arm), when the model can tell which policy is running but
  cannot yet see the failure. In an earlier exploration on the Lift task the gap was much larger (0.90-0.95 against
  0.31-0.64).
- **Lockbox.** Simulator checkpoints 8 and 11 plus 20% of checkpoints 7, 9, 10 and 12, and 2 whole real-arm policies
  (molmoact2 and grootn1.7, drawn by a rule fixed before any model existed), were opened once, on Nov 30 (moved from
  Dec 1 by a dated note in the plan, agreed by the team), after the model, threshold and code were frozen and signed.
  Split rules and counts: `reports/data_card.md`; the opening record: `reports/lockbox/OPENED.json`.
- **Fixed early prefixes.** Real-arm failures run much longer than successes, so length alone gives the answer away.
  Models see only the first T seconds (2, 4, 5, 6 or 8 s on the real arm; 0.75 to 3 s in the simulator), and attempts
  that already ended before T are dropped at that time.
- **Nested cross-validation.** Hyperparameters, alarm thresholds and calibration are chosen on validation folds inside
  the training data, never on the test fold.
- **No SMOTE.** Class balance is compared three ways: validation threshold only, class weights, undersampling.
- **Known data quirks.** Step 0 of the simulator's can-to-gripper pose is junk and is skipped; the real-arm "Push the
  Displayport cable" task has no successes, so it gets no per-task threshold or false-alarm rate.
- **Everything pre-registered.** Every experiment, its plot and what each outcome would mean are in
  `experiments/analysis_plan.md`, written before it ran; changes are dated notes, never silent edits.

## 6. Results

**Lockbox results (the headline; opened once, Nov 30).** Frozen models and thresholds from the signed memo, scored once
by `scripts/lockbox_run.py --open-lockbox` on attempts nobody had looked at. Every figure is copied from
`reports/lockbox/RESULT.md`. "Beats" and "clearly beats" as defined below.

| Question | Lockbox result |
|---|---|
| **Real arm, 2 unseen policies (grootn1.7, molmoact2), 5 s, 10% false-alarm target: ML vs the best rule (E1)** | **M3_gbt_grip catches 48.9% of failures (95% CI 44.8 to 53.1%), the best rule R1 33.5% (29.7 to 37.4%): +15.4 points (CI +11.0 to +20.2), ML clearly beats the rule.** ROC-AUC 0.810 vs 0.593 (DeLong p = 3.7e-14). ML wins on both policies (grootn1.7 42.1% vs 25.5%, molmoact2 51.4% vs 36.4%). As on development data, part of the lead is extra alarms: ML alarms on 11.7% of successes (CI 6.7 to 17.4%), R1 on 6.5% (2.7 to 10.5%). 700 attempts still running at 5 s, 546 failures |
| **Simulator, unseen checkpoints 8 and 11, 2.25 s, 5% target (E2, panel A, headline)** | Full sensors: RF (M2_rf) 45.7% vs the best rule R5 39.6%: +6.1 points (CI +1.5 to +10.9), **ML clearly beats the rule**; ROC-AUC 0.864 vs 0.744. Cheap sensors, the deployed rule R11: 31.8%. 600 attempts, 374 failures |
| Simulator, held-out attempts of checkpoints 7, 9, 10, 12 (E2, panel B, secondary, never pooled with A) | RF 47.2% vs R5 37.3%: +9.9 points (CI +0.0 to +18.6), **no clear difference** (the interval touches 0); ROC-AUC 0.908 vs 0.756. 239 attempts, 142 failures |
| Cost (E17), share of the no-monitor cost removed at 10 : 1 : 0.2 | Real arm: ML 27%, 38%, 44% at 5%, 10%, 20% failures, R1 21%, 28%, 31%. **The ranking flips inside the 5-20 weight range:** with a missed failure worth 5 false alarms or less, R1 is cheaper; from 10 up, ML. Simulator panel A: R11 (cheap) ranks first for weights 5 to 20 (robust), then M2_rf, then R5 |
| **Deployment bar (E18)**: at least 12 resets prevented per 8-h shift and at most 6 false alarms per hour (300 attempts/h, 5% failures) | **Fail for every deployed monitor, on false alarms only.** Real arm M3_gbt_grip: 58.6 resets prevented per shift (CI 53.3 to 63.6) but 33.3 false alarms per hour (20.3 to 48.1). Simulator panel A: R11 35.7 and 26.5; M2_rf 52.2 and 24.0. Saved shares from E16 (1.9 s stop): 0.93 to 1.00, upper bounds |
| Not run on the lockbox | The plan's E1 panel at 2, 4, 6, 8 s (only the 5 s model was frozen); the cheap-sensor ML model and the adaptive monitor A5 (not frozen; R11 is deployed there). Every other experiment is development data only |

**Development results (Nov 27, lockbox not opened).** These come from the development data only, with unseen-policy
folds, and are not the headline numbers. Each figure is copied from the file named next to it. "Beats" means the paired
95% interval of the detection difference (same attempts) lies above 0; "clearly beats" adds at least 5 points.

| Question | Development result | Source |
|---|---|---|
| Real arm, 5 s, 10% false-alarm target: ML vs the best rule (E1) | The best rule, R1 (gripper fully shut), catches 40.2%. LR (36.8%) and RF (34.6%) do not beat it, and R1 beats RF. The one-class model (M4, 29.2%) and the sequence model (M5, 36.4%) do not beat it either. Only gradient-boosted trees with 8 gripper features (M3_gbt_grip, E21) beat it: 45.8%, +5.6 points (CI +1.8 to +9.4) | `reports/selection_memo.md`, `reports/task02/combined_armnetbench.md` |
| ...but at what false-alarm rate? | M3_gbt_grip alarms on 13.3% of successes (CI 10.0 to 16.9%), R1 on 10.0%: part of its lead is extra alarms (38 against 28.5 false alarms per hour) | `reports/e24/RESULT.md` |
| Do the gripper features or the model make the gain? (E24) | Given the same 8 gripper features, LR (-3.8 points) and RF (-1.3) gain nothing, and GBT + gripper clearly beats both (+12.8, +12.5). The gain needs GBT and the features together. It is specific to 5 s: at 6 s RF + gripper beats it, at 4 and 8 s it ties | `reports/e24/RESULT.md` |
| Simulator, 2.25 s, 5% target, cheap sensors (E2) | The best model is now the sequence model M5 (39.2%; LR and RF 36.6%), against the best rule R11 (command jitter) 34.8%: +4.4 (CI -0.5 to +9.8), no clear difference, so the rule is recommended. The simplest-adequate rule picks M5, because LR's lower bound against it (-6.6 points) is just outside the 5-point margin; M5 is reported but not frozen, since R11 is what is deployed (team decision, Nov 28) | `reports/selection_memo.md`, `reports/task04/summary.md` |
| Simulator, full sensors (object state) | RF 46.2% clearly beats the best rule R5 (gripper-to-can distance) 39.2%: +7.0 (CI +3.3 to +10.7). M5 (40.4%) and M4 (30.4%) are below RF | `reports/selection_memo.md` |
| Does each ML step earn its place? (E10) | Simulator: RF over LR only with full sensors (LR does not match RF there); GBT is below both (27% cheap, 38% full). Real arm: GBT alone ties LR at 5 s; GBT earns its place only with the gripper features. At the headline times the one-class model (M4: 29% on the real arm, 24% cheap and 30% full in the simulator) is below every supervised model, and the sequence model (M5: 36%, 39%, 40%) is not clearly better than the best rule. M5 clearly beats it at 3 s in the simulator (cheap +7 points, full +10) and at 2, 6 and 8 s on the real arm (+12, +17, +10), but loses to S1 at 4 s; M4 beats it only very early (0.75 and 1.5 s in the simulator, 2 s on the real arm) | `reports/selection_memo.md`, `reports/task07/`, `reports/task04/summary.md` |
| Is the camera worth it? (E12, E17) | Object state adds +9.7 points of detection (95% CI +5.9 to +13.5). The cost-based gate A5 is no better than random tracking, so the adaptive-monitor hypothesis is not supported. By cost, cheap sensors alone are cheapest in the reference cell (missed-failure weights 5 to 20) | `reports/task03/decision_robomimic_t45.md` |
| Does the camera survive real-world faults? (E13) | Yes. At the realistic setting (10 mm and 5 deg noise, 200 ms delay, 15% lost frames) no detection is lost (always-on tracking keeps 1.09 of its clean detection, the 10% uncertainty band 1.00). Across the sweep every setting keeps at least 90% of its clean detection, but at 20 mm camera noise the ratio falls to 0.94-0.99 for A1 at 10-50% tracking and for full sensors. For three of these four monitors the interval reaches below 0.90 there, so the pass is not certain. False alarms rise from 7.2% to 9.7% for always-on tracking. R11 is not affected (it reads only the arm commands). Tested on recorded attempts, not in the closed loop; a repeat on a second computer gave the same 352 rows | `reports/e13/RESULT.md`, `evaluation/IMPERFECT_SENSORS.md` |
| More training policies? (E7) | 27%, 24% and 31% detection with 1, 2 and 3 training checkpoints, with a wide spread: no evidence that more help | `reports/task03/learning_curve_robomimic.csv` |
| Within one policy vs a new one (E4) | Gain of GBT over the best rule in ROC-AUC, inside one policy against on an unseen policy, same attempts. Can: similar (cheap +0.036 vs +0.057, full +0.105 vs +0.129), so the monitor transfers between checkpoints. Real arm at 5 s: much larger within a policy (+0.239 vs +0.167, difference +0.072, CI +0.036 to +0.108), so a new policy costs about a third of ML's advantage, and the plan recommends retraining or re-tuning per policy | `reports/e4/RESULT.md` |
| Is the warning early enough? (E16, with the stop time measured in the Task 08 run: median 1.9 s, 95th percentile 3.35 s, longest 3.75 s, hold + return home, 81 stops, all from the timeout at step 131; a stop at step 45 was not measured) | Can, dropped cans, single check at 2.25 s: 16-22% of the 178 automatic 'drops' are caught. With a 1.9 s stop, R11 (deployed, cheap) stops 62% of the drops it catches in time, 11.8% of all drops; RF (full) 55%, 9.0% of all; M5 only 33%, 7.3% of all, because many of the drops it catches happen too soon after the alarm; R5 31%, 5.6% of all. R11 and RF are above the plan's 50% line, but their intervals reach below it. False alarms on the 391 successes: R11 5.1%, RF 7.2%, M5 4.9%, R5 4.9%. A rerun gave the same result rows. **Exploratory:** these use the automatic 'drop' labels, which failed the task 06 gate (only 4 of 10 watched 'lifted then dropped' were real drops), so they mix real drops with held, lowered cans and say nothing reliable about real drops. Never-lifted and not-placed failures leave 5.25 s to the attempt's end, and on the real arm 19-24 s remain (both upper bounds) | `reports/e16/RESULT.md` |
| Fast enough for a 20 Hz loop? (E14) | Yes. Inside the Docker container the per-step round trip is 1.0 ms median and 3.0 ms at the 99th percentile; the step where the frozen real-arm model runs takes 3.3 ms median, 7.1 ms worst (target: under 10 ms). Called from Windows through Docker Desktop's port mapping each request takes about 44 ms whatever the model does, which is transport: run the caller next to the container (same Docker network, WSL or Linux) | `reports/e14/RESULT.md` |
| Deployment bar (E18) | Not decided yet. At the operating points false alarms run at 25 to 38 per hour on the real arm (bar: 6). At the bar's own rate (2.1% of successes, 6 per hour) the bar needs at least 10% of failures caught and stopped in time (12 resets per 8-hour shift at 5% failures). Some models catch more than that on development data (real-arm LR 15.7% at 5 s), but whether the warnings come early enough to stop (E16) is not measured yet. The verdict comes from the lockbox | `reports/task02/combined_*.md`, `configs/costs_and_bar.json` |

| Real arm, unseen policies: detection vs false alarms | Deployment bar (E18) |
|---|---|
| ![E1 lockbox curves](reports/lockbox/e1_curves.png) | ![E18 deployment bar](reports/lockbox/e18_bar.png) |

*Left: the ML monitor's curve lies above the rule's (pooled over tasks) across the whole range; dots and boxes are each one's operating
point with its 95% box. Right: resets prevented against false alarms per hour; the green region is the bar, and every
deployed monitor lies to its right (too many false alarms).*

**What the development results say so far.** Machine learning earns its place in two cases only: when it can see where
the can is (simulator, full sensors), and on the real arm when gradient-boosted trees get gripper features. With the
robot's own sensors alone, a well-built rule does as well. Both are pre-registered outcomes. The lockbox (above)
confirmed both ML gains on unseen data, and the real-arm gain was larger there (+15.4 points) than on development data
(+5.6).

**Closed loop (E3), simulator.** The frozen monitors were run inside a live stop-and-retry loop on a robot policy we
trained ourselves (200 attempts per setup, the same seeds 3003-3202, run once, `reports/closed_loop/stop_and_retry_s3003_n200.md`).
- *The loop.* The simulator asks the API for the risk at every step. On an alarm the arm holds still, returns home with a
  joint-space move and retries, at most twice; a third alarm calls a person. The can is not put back. The loop refuses any
  R11 setting or random-forest file that is not the frozen one. Two faults were fixed before any comparison: reading the
  sensors changed the policy's next observation, and driving the gripper straight home left the arm stuck in 3 to 4 of 18
  test stops (the joint-space move reached home in all 18). Details: `sim/STOP_AND_RETRY.md`.
- *Result.* Neither the rule R11 nor the frozen RF raised a single alarm (0 of 23 failures caught, no false alarm on 177
  successes), so both equal the no-monitor setup: 177 of 200 picks, 180.0 per hour (CI 134.9 to 257.4). This is not a win
  for the monitors. A timeout was not clearly different (171.9 per hour, -8.1, CI -27.8 to +10.0): it stopped all 23
  failures but rescued only 1, and it stopped 12 attempts that would have succeeded (11 still picked on a retry, 1 lost).
- *Measured.* Stop time: median 1.9 s (95th percentile 3.35 s, longest 3.75 s) over 81 stops, all timeout stops at step
  131. API: 58,784 calls, median 4.2 ms, 99th percentile 19.8 ms, longest 170.7 ms; the run was not paced in real time.
- *Why no alarm* (`reports/closed_loop/why_no_alarm.md`, checked after the run, changes nothing in it). The loop can alarm:
  32 of 32 replayed development decisions (16 per monitor) equal the offline ones. Slightly older sensor readings are not
  the cause (RF's risk changes by at most 0.0024). On 20 tuning seeds R11's scores are at most 0.075 (threshold 0.408),
  because our policy moves much more smoothly, and RF's risks overlap between failures (0.63 to 0.79) and successes (0.59 to
  0.82, threshold 0.81). So the monitors, trained on the dataset's policies, do not transfer to ours (the same lesson as
  E25 on the real arm: a new policy needs some of its own data). It does not show that early warning fails on the policies
  they were built for.
- *Repeat.* A rerun of seeds 3003-3022 on a second computer gave identical rows (80 attempts, 3 stops).

## 7. Error analysis and failure cases

**Development data (E15).** The failure types are task 01's automatic estimates from the can's height. The plan trusts
them only if a blind check of 30 watched replays (10 per automatic type) agrees on at least 27, and otherwise says to
report per-type results only for the watched sample. **It did not: 22 of 30 agree (73%, 95% CI 56-86%)**
(`reports/task06/label_check.md`, watched blind, Nov 28; labels written before scoring). "Never lifted" agrees 10 of 10,
"lifted, not placed" 8 of 10, "lifted then dropped" only 4 of 10. The misses are systematic, not noise: the rule looks at
the can's height only, so a can lowered while still held (or set on the divider) counts as dropped (4 clips), and a can
shoved or flung upward without being gripped counts as lifted (3 clips, plus one 6 cm lift just over the 5 cm cut-off).
A rule that also uses the gripper would fix both patterns, but it was found by looking at these clips, so it would be
exploratory.

**Correction (Dec 2).** An earlier version of E15 still reported per-type results on all 569 development failures with
the automatic labels. That did not follow the plan's rule and has been corrected: the primary E15 analysis
(`scripts/e15_watched_sample.py`, `reports/e15/RESULT.md`) now uses only the 30 watched attempts and their watched labels
(14 never lifted, 4 dropped, 12 lifted but not placed). The gate is enforced in code and tested
(`tests/test_e15_watched.py`). Nothing was retrained or re-thresholded; the saved development predictions, the binary
labels, the splits and every lockbox result are unchanged. The automatic-label analysis is kept, unchanged, as
exploratory only (`reports/e15/RESULT_exploratory_automatic_labels.md`).

- **Which failures are missed (watched sample).** At 2.25 s, RF with full sensors catches 4 of 14 watched "never lifted"
  (29%, 95% CI 12-55%), 1 of 4 real drops (25%, 5-70%) and 1 of 12 "lifted, not placed" (8%, 1-35%). The intervals
  overlap widely, so the sample cannot rank the types. It was drawn 10 per automatic type, not at random, so these rates
  describe the 30 watched attempts; a stratum-weighted estimate for all development failures is in the result file and
  is just as wide. The sample is also noisy in a way we can measure: in the one type where labels fully agree (automatic
  "never lifted"), the 10 watched attempts were caught 2 times, against 63% of all 362 such failures (chance of 2 or
  fewer: 0.007).
- **The prediction written in advance is inconclusive.** We expected object state to help most for dropped cans. On the
  watched sample the difference in gain (drops minus never lifted) is 0 points, 95% CI -29 to +33, for RF at 2.25 s, and
  every model and time is inconclusive. With 4 real drops the test cannot confirm or reject the prediction. (The
  exploratory automatic-label analysis showed the opposite direction, -16 points, but on labels that failed the gate.)
- **Case studies** (RF, full sensors, 2.25 s; `reports/e15/cases.csv`). The 5 most confident missed failures carry the
  automatic label "lifted then dropped", but none was in the watched sample, so whether they are real drops is
  unverified: they are confident misses in which the can had been lifted. Their risk falls from about 0.6 at 0.75 s to
  about 0.03 at 2.25 s, as the can is lifted and the attempt looks fine. The 5 most confident false alarms are successes
  that looked like failures from early on (risk 0.9 or more by 2.25 s).
- **The sensors behind each case** (`scripts/e15_case_explanations.py`, `reports/e15/case_explanations.md`). Each case
  was rescored by its own held-out fold model, rebuilt from task 02's saved settings (all 10 scores match `cases.csv`),
  and the score was split into per-feature path contributions (base rate + contributions = score). In all 10 cases the
  camera's can position carries most of the decision (0.29 to 0.41 of the 0.40 to 0.48 move away from the base rate),
  mostly the can's height (95-100% of the camera's part for the missed failures, 76-93% for the false alarms). The 5
  missed failures: the can was already 0.19 to 0.33 m up at 2.25 s, so the model saw a lifted can and said "fine"; what
  went wrong afterwards is labelled only automatically (a drop, by the height rule) and was not watched. The 5
  false alarms: at 2.25 s the can was at its starting height (three never moved; demo_2842 and demo_2986 had risen about
  3 and 2 cm and come back down), the hand was 4 to 17 cm from it and the gripper command was still "open"; these were
  slow successes that grasped late. So at 2.25 s the full-sensor monitor works mainly as an "is the can up yet?" check: it
  can miss failures that come after a good lift and flags slow but correct grasps. This reading rests on the recorded
  sensor values, not on the failure-type labels.

Early enough to stop in time (E16, stop time from the Task 08 run, median 1.9 s): the dropped-can lead times use the
automatic "lifted then dropped" group and its automatic drop moment, which the watched sample cannot replace (it has no
verified drop moment). They are therefore **exploratory**: R11 stops 62% of the automatic "drops" it catches, 11.8% of
all of them; RF 55%, 9.0% (section 6). No conclusion about real drops is drawn from them. The plan opens the lockbox only for E1, E2, E17 and E18, so
this analysis is not repeated there; the deployment bar (E18) uses these development saved shares.

## 8. Responsible ML

1. **Data leakage.** Three leaks were found in the data and closed before training: attempt length gives the outcome away
   on the real arm (fixed early prefixes only), a random split lets the model recognise the policy (unseen-policy
   splits; E5 shows a random split overstates ROC-AUC by up to +0.15 at the earliest times; in E6 a classifier names the
   policy from its first seconds with balanced accuracy 0.64 on Can and 0.80 on the real arm, against 0.25 and 0.20 by
   chance; an independent repeat reproduces both and a random forest reaches 0.66 and 0.86, `reports/task06/policy_guess.md`),
   and step 0 of the simulator pose is junk (skipped). `tests/test_splits.py` fails if a lockbox attempt
   enters development;
   `tests/test_features.py` fails if any feature reads a step after time T, if a
   real-arm attempt that ended before T is padded instead of dropped, or if a feature depends on attempt length.
2. **Robustness and distribution shift.** A deployed monitor always meets a robot policy it has not seen; every number is
   measured that way, and the lockbox adds two never-touched policies. Development data already shows the cost of this: a
   threshold set for 5% false alarms on the training policies gives 1% to 18% on a held-out simulator checkpoint, and 2%
   to 40% on a held-out real-arm policy (`diffusion`), even though the average lands near the target. So a deployed
   monitor needs its threshold reset on a few successful attempts of each new policy before it is trusted.
   Imperfect sensors (E13): with camera noise, delay and lost frames at the realistic setting the monitor keeps all its
   detection (at least 90% everywhere in the sweep; 0.94-0.99 at 20 mm noise for A1 and full sensors), but always-on
   tracking raises false alarms from 7.2% to 9.7%, so faults cost alarms rather than catches (`reports/e13/RESULT.md`).
   Within one policy against a new one (E4): on Can the gain over the rule is the same, but on the real arm a new
   policy costs about a third of it (ROC-AUC gain +0.24 within a policy, +0.17 on an unseen one), so the monitor should
   be re-tuned on each new real-arm policy (`reports/e4/RESULT.md`).
3. **Human oversight and the cost of wrong predictions.** The monitor suggests an abort; the operator stays in the loop.
   A false alarm costs about 11 s, a missed failure about 109 s, and too many alarms get ignored, so the operating point
   is set by false alarms per hour, not by accuracy. On the lockbox every deployed monitor fails the deployment bar on
   false alarms (24 to 33 per hour against at most 6), while it prevents far more resets than required (36 to 59 per
   shift against 12). By the plan's pre-registered reading, a fail on false alarms with a pass on resets means the
   monitor needs a slower cell or a stricter threshold, not that it is useless. In a real cell it should run with an
   operator who confirms each stop, not abort on its own.
4. **Explainability.** Each alarm shows the sensors that drove it (per-feature contributions), so an operator or integrator
   can check whether the reason makes physical sense. The section 7 case studies show the reasons do make physical sense but also show the monitor's limit: every confident miss and false alarm comes down mainly to the can's height at 2.25 s (`reports/e15/case_explanations.md`). An operator seeing "can not lifted yet" as the reason can tell a slow grasp from a real failure, which is the point of showing it.
5. **Checking our own results.** Two scripts that should agree are checked against each other on every run. On Nov 26 this
   caught a bug: the adaptive monitor (task 03) set its alarm threshold on differently calibrated risks than the ones it was
   applied to, so its cheap-sensor monitor raised false alarms on 1.5% of successes instead of about 7%. That inflated the
   camera's benefit from about 10 points to 19. After the fix, task 03 reproduces task 02 exactly, it prints this check on
   every run, and `tests/test_calibration.py` fails if the bug returns. The bug was found on development data, before the
   lockbox was opened.

## 9. Recommendation and when not to use it

**Final recommendation (lockbox, Nov 30; `reports/lockbox/RESULT.md`).**
- **Real arm: use the ML monitor (M3_gbt_grip) instead of the best rule.** On 2 policies it never saw it catches 48.9%
  of failures at 5 s against R1's 33.5% (+15.4 points, CI +11.0 to +20.2), with ROC-AUC 0.81 against 0.59. Say with it
  that it raises more false alarms than the rule at this setting (11.7% against 6.5% of successes), and that the
  ranking by cost depends on the cell: where a missed failure costs no more than about 5 false alarms, R1 is cheaper.
- **Simulator: with object tracking, use the random forest** (+6.1 points over the best rule on unseen checkpoints,
  clearly beats). With the robot's own sensors only, the rule R11 stays deployed.
- **Not as an automatic abort yet.** Every deployed monitor fails the deployment bar on false alarms (24 to 33 per hour,
  bar 6) while passing on resets prevented. Run it as a warning that an operator confirms, or in a slower cell, or with
  a stricter threshold set on that cell's own successes. Where the bar must be met on its own, R1 meets it in more
  cells than the ML model (section 4, `reports/lockbox/operating_envelope.md`): keep the rule there.
- **When we would withdraw the recommendation.** If, on a new robot's first labelled attempts, the monitor does not
  catch more failures than R1 at the same false-alarm rate (as happened on SmolVLA in development, E25); if its false
  alarms in the cell run above the rate the operator accepts; or if the cell's failures happen mostly after the 5 s
  check (drops after a good lift, section 7), where an early warning cannot help.

**How one decision was made and kept (initial finding, follow-up test, effect on the recommendation).**
1. *Initial finding:* on the real arm, no model beat the best rule R1 with the shared features: LR 36.8%, RF 34.6%,
   GBT alone tied LR, against R1's 40.2% (development, unseen policies). Per-robot rescaling of the sensors (E20) did not
   help either.
2. *Follow-up 1 (E21):* 8 gripper features (when the gripper was told to close, how far it closed, its tracking error).
   GBT with them catches 45.8%, +5.6 points over R1 (CI +1.8 to +9.4): the first model to beat the rule.
3. *Follow-up 2, controlled (E24):* was it the features or the model? Given the same 8 features, LR and RF gain
   nothing (-3.8 and -1.3 points), and GBT + gripper beats both by about 12.5 points. The gain needs both, so the simpler
   models were not enough and GBT + gripper was frozen (signed memo, Nov 29), with its higher false-alarm rate stated.
4. *Test on unseen data (lockbox, Nov 30):* +15.4 points over R1 on two new robots, so the choice was kept. Because
   these features were designed after looking at development results, the lockbox was the honest check, and it held.
5. *Effect on the recommendation:* use the ML monitor on the real arm as an operator-confirmed warning; its extra
   false alarms (11.7% against 6.5%) are why it is not an automatic abort and why the rule stays where the bar decides.
- **On a new robot policy, collect some labelled attempts first.** The lockbox policies worked, but on development data
  two of five policies (Diffusion, SmolVLA) did not (E25: `reports/e25/RESULT.md`); adding some of the new policy's own
  attempts fixed both. Until then, compare the monitor with the rule on that robot's first attempts.

**What the development data pointed to before the lockbox (preview memo).** Real arm: gradient-boosted trees with gripper features
(M3_gbt_grip), the only model that beats the best rule, with its higher false-alarm rate stated next to it. Simulator,
robot's own sensors only: the rule R11, because no model beats it (the best, M5, by +4.4 points, not clearly). Simulator with object state: random forest.  Whether
any of them is worth deploying is still open: that is the deployment-bar verdict (E18), which needs the lead times (E16)
and the lockbox. Source: `reports/selection_memo.md`.

Known in advance; not to be used:
- on a robot policy very different from the training ones without checking it first: performance on unseen policies is
  the honest estimate, and it is lower than within-policy performance;
- in cells much faster than the reference cell without retuning: the same false-alarm rate gives more false alarms per hour;
- as a safety system: it predicts task failure, not collisions or harm to people;
- on a new robot policy with the threshold tuned elsewhere: on development data, a held-out policy's false-alarm rate
  ranged from 2% to 40% at a 10% target, so the threshold has to be reset on that policy's own successful attempts first.

- to catch failures that happen after a good lift (such as drops): its decision at 2.25 s rests mainly on whether the can
  is up yet (section 7 case studies). How well it catches real drops is not established: only 4 real drops were
  watched (1 caught), and the 16% on the automatic "drop" group is exploratory, on labels that failed the check.

Known limitations: the lockbox holds 34% of the real-arm attempts (2 whole policies of 7) and 47% of simulator checkpoints
7 to 12, so development has only 5 real-arm policies and its intervals are wide (kept as built: it was frozen before any
result, `reports/data_card.md`). The real-arm winner's gain comes from 8 gripper features designed after looking at
development results (E20 failed, E21 worked), so its development lead may be optimistic. How much the monitor leans on
recognising the policy depends on the model (E6, unseen policies): on the real arm at 5 s, logistic regression loses 13
points of detection without the commanded positions and tracking error (37% to 24%), the plan's "partly recognises
policies" outcome, while a random forest loses none (29% either way); tracking error is also a genuine sign of trouble,
so not all of the drop is identity. On Can with full sensors, the position and can-state features alone beat all
features (49% against 29% for logistic regression, 44% against 38% for the random forest). That was found on
development data after the fact, so on its own it is not a reason to change the frozen features. The real-arm policies
are partly trained, so they fail far more often (75%) than a factory cell would
(we reweight to 5-20% failures); the real arm has no object position, so the camera question is answered in simulation
only; the closed-loop test uses a policy we trained ourselves. At 2.25 s into an attempt many failures have not shown yet
(the earliest success comes at step 44, and most failures are attempts that never lift the can), so early warnings trade
detection for time to stop: waiting to 3 s raises detection to 47-66% on development data, but leaves less time to abort.

## 10. Using the system

**API (task 05; Docker image in task 09).** Build the models once (about a minute; development data only), then start
the server:
```
python serving/monitor.py
uvicorn serving.api:app --port 8000
```
Open http://127.0.0.1:8000/docs to try every endpoint in the browser.

For the real arm the API serves the frozen model, M3_gbt_grip (`models/final_armnetbench_cheap.joblib`, committed),
and refuses the file if its SHA-256 differs from `configs/frozen_model.json`. It is checked once, at 5 s, and each check
also returns the calibrated failure `probability`. `/health` says which model is served (`"frozen": true`). No dataset
is needed to serve it: `python scripts/try_one_case.py --url http://127.0.0.1:8000` runs 8 recorded attempts against the
server and checks every answer (start here, at the top).

| Endpoint | What it does |
|---|---|
| `GET /health` | status; per dataset, the readings to send at each step (in order), the check times and the model |
| `POST /session` | start an attempt: `{"dataset": "armnetbench"}` or `"robomimic"`; returns a `session_id` |
| `POST /session/{id}/step` | send one step (20 Hz): `{"readings": [...]}`; at each check time the risk is computed, and the reply says whether an alarm has fired so far |
| `GET /session/{id}`, `DELETE /session/{id}` | what the attempt has seen so far; end it |
| `POST /predict` | a whole prefix at once: `{"dataset": ..., "readings": [[...], ...]}`; the result at every check time it reaches |

Readings per step: real arm (`armnetbench`) `joint_pos0..5` then `joint_cmd0..5` (12 numbers), checked once at 5 s;
simulator (`robomimic`) end-effector position (3), gripper (2), joint positions (7), joint velocities (7) and the
commanded action (7), 26 numbers. On the simulator the memo's deployed monitors are chosen per session with
`"monitor": "rule_R11"` (cheap sensors) or `"M2_rf_full"` (the frozen RF; 33 numbers, adding the can's position and its
offset and distance to the gripper), both checked once at step 45 (2.25 s). The default simulator monitor is a
development placeholder built by `python serving/monitor.py` (needs the data). The API makes exactly the features the
evaluation used (checked in `tests/test_api.py`).

**When a reading is missing or wrong.** A step with a missing reading (`null`), a non-number or the wrong count is
refused with HTTP 422 and a reason naming the bad reading, and nothing is stored, so the attempt can continue: the
controller resends its last good reading. On the 8 recorded attempts this left every alarm decision unchanged (risk
moved by at most 0.015; `python scripts/try_one_case.py --dropout`, `tests/test_api.py`). An unknown session gets 404.
If the API does not answer at all, the cell has no warning for that attempt and falls back to what it does today (the
attempt runs to the end or to its timeout); the operator is not told that an attempt is fine when it was not checked.

Example (Python):
```python
import requests
url = "http://127.0.0.1:8000"
sid = requests.post(f"{url}/session", json={"dataset": "armnetbench"}).json()["session_id"]
for row in readings:                       # 12 numbers per step, 20 per second
    r = requests.post(f"{url}/session/{sid}/step", json={"readings": row}).json()
    if r["alarm"]:
        print("stop and retry at", r["time_s"], "s, risk", r["first_alarm"]["risk"])
        break
```

**Docker (task 09).** The same API in a container, with the pinned package versions and no data inside:
```
docker build -t robot-failure-monitor .
docker run -d --rm --name rfm -p 8000:8000 robot-failure-monitor
curl http://127.0.0.1:8000/health
docker stop rfm
```
Build it after the freeze: the image copies `models/` and `configs/`, so it serves exactly the frozen files. The first build
takes about 10 minutes; give the container a few seconds to start before calling it. `tests/test_docker_files.py`
checks that `requirements-api.txt` pins the same versions as `requirements.txt`.

**Dashboard.** With the API running, `streamlit run dashboard/app.py` replays a real-arm attempt with both camera
videos, sends its readings to the API step by step, and shows the risk at the deployed model's single check (5 s), the alarm
moment, the best rule's (R1) alarm and the five features that raised the risk most (the model's own SHAP values); the true
outcome is shown only when the video ends. It can also show the held-out evaluation scores (checks at 2, 4, 5, 6 and 8 s),
because on development attempts the deployed model's own risk is optimistic. A made-up example works without any data or
API. It covers the real arm only and replays recorded attempts; it has not been connected to a live robot. Checked on a
clean copy: `reports/reproduction/dashboard_check.md`.

![Dashboard: a failed attempt, ML alarm at 5 s](reports/reproduction/dashboard_video_fail_ep0.png)

Screen recording of the dashboard (85 s): [`reports/figures/dashboard_demo.mp4`](reports/figures/dashboard_demo.mp4).
It replays three development attempts with their held-out scores (each attempt's robot left out of training): a
failure caught at 5 s, a success with no alarm, and a missed failure. The lockbox results are in section 6.

## 11. Setup

Requires Python 3.11 to 3.13 and Git. Docker Desktop is needed for the API.

Windows (Command Prompt):
```
git clone https://github.com/abdallahmakkee/Robot-Failure-Monitor-Project
cd Robot-Failure-Monitor-Project
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python scripts/download_data.py
```
In PowerShell, activate with `.venv\Scripts\Activate.ps1`; on macOS or Linux, `source .venv/bin/activate`. The download
is about 1.5 GB (add `--videos` for the 25 dashboard videos, 2.9 GB); finished files are skipped and broken ones resume.

## 12. Reproducing the results

From the project folder with the virtual environment active, in this order:

| Step | Command | Output | Time |
|---|---|---|---|
| 1. Clean the data and EDA | `python scripts/clean_eda.py` | `data/processed/`, `reports/eda/` | minutes |
| 2. Problem numbers | `python scripts/problem_numbers.py` | `reports/problem/` | minutes |
| 3. Check the frozen splits | `python scripts/make_splits.py --check` | confirms `data/splits/` | seconds |
| 4. Logistic regression and random forest | `python scripts/task02_baselines.py --dataset all` | `reports/task02/`, `reports/predictions/` | about 3.5 h (1.6 h simulator, 1.8 h real arm; the two datasets can run in parallel in two windows) |
| 5a. Gradient-boosted trees (M3) | `python scripts/task07_gbt.py --dataset all` | `reports/task07/`, `reports/predictions/*_M3_gbt.csv` | about 1.2 h |
| 5b. GBT + gripper features (E21), then E20, E22, E23 | `python scripts/task07_gbt.py --dataset armnetbench --gripper`, `python scripts/task07_gbt.py --dataset all --policy-norm`, `python scripts/task07_extras.py` | `reports/task07/grip/`, `pnorm/`, `extras/` (each with `RESULT.md`) | 25 min, 40 min, seconds |
| 5c. Rules | `python scripts/task03_rules.py`, then `python scripts/task03_rules_summary.py` | `reports/rules/`, `reports/predictions/*_R*.csv` | about 15 min |
| 5d. One-class (M4) and sequence (M5) models | `python scripts/task04_models.py`, then `python scripts/task04_summary.py` | `reports/task04/`, `reports/predictions/*_M4_oneclass.csv`, `*_M5_sequence.csv` | about 13 h for M5 on a CPU |
| 6. One table with every model and rule | `python scripts/task02_baselines.py --merge` | `reports/task02/combined_*.md` | seconds |
| 7. Adaptive monitor and cost curves (headline time, 2.25 s) | `python scripts/task03_adaptive.py` | `reports/task03/` | 2 to 6 min |
| 8. Model selection memo | `python scripts/select_and_freeze.py` | `reports/selection_memo.md` | seconds |
| 8a. Freeze the real-arm model the memo picked (M3_gbt_grip, development data only) | `python scripts/freeze_gbt_grip.py` | `models/final_armnetbench_cheap.joblib`, its entry in `configs/frozen_model.json` | 1 min |
| 9a. Simulator (WSL or Linux, see `sim/requirements-sim.txt`): train our robot policy, replay attempts as video | `python sim/make_bc_rnn_config.py`, then `python -m robomimic.scripts.train --config configs/bc_rnn_can_ph.json`; `python sim/show_arm.py` | `experiments/results/bc_rnn_can_ph/`, `sim/videos/` | about 10 h (CPU); minutes |
| 9b. API | `python serving/monitor.py`, then `uvicorn serving.api:app --port 8000` (section 10) | `serving/artifacts/` | 1 min |
| 9c. API in Docker | `docker build -t robot-failure-monitor .`, then `docker run --rm -p 8000:8000 robot-failure-monitor` (section 10) | a local image | about 10 min the first time |
| 9d. Lockbox run (E1, E2, E17, E18) | `python scripts/lockbox_run.py` (dry run on development data, any time); `python scripts/lockbox_run.py --open-lockbox` was run once on Nov 30 and now refuses (`reports/lockbox/OPENED.json`) | `reports/lockbox_dryrun/`; `reports/lockbox/` | about 1.5 min |
| 9e. Closed loop (WSL or Linux) and dashboard | see `sim/STOP_AND_RETRY.md` (`python sim/stop_and_retry.py ... --seed 3003 --tag s3003_n200`); `streamlit run dashboard/app.py` with the API running | `reports/closed_loop/`; the dashboard page | about 2 h; seconds |
| 9f. Reviewer cases (no data needed) and where the monitor stays useful | `python scripts/try_one_case.py --dropout`; `python scripts/operating_envelope.py` (`python scripts/make_reviewer_cases.py` rebuilt the cases, needs the data) | checks printed; `reports/lockbox/operating_envelope.md` | 1 min; seconds |
| 10. Check that a fresh machine reproduces everything | `python scripts/check_reproduction.py` | `reports/reproduction/checklist.md` | 1 to 2 h |

Add `--quick` to steps 4 and 7 for a few-minute smoke test. `python -m pytest -q` runs the unit and leakage tests.
The frozen models are in `models/`, with their checksums in `configs/frozen_model.json`.

## 13. Repository structure

| Folder | Contents |
|---|---|
| `configs/` | Frozen settings: costs and deployment bar, imperfect-sensor settings, frozen-model record |
| `data/processed/`, `data/splits/` | Cleaned attempt lists and frozen splits (raw data is downloaded, never committed) |
| `features/` | Shared feature module (`build.py`: summaries of the first T steps; `predictions.py`: the shared prediction-file format) |
| `models/` | Frozen final models (committed; SHA-256 in `configs/frozen_model.json`) |
| `examples/` | 8 recorded real-arm attempts (lockbox) with their expected answers, for `scripts/try_one_case.py` |
| `evaluation/` | Cost model and deployment bar, imperfect-sensor wrapper |
| `experiments/` | `analysis_plan.md`: every experiment, written before it ran |
| `scripts/` | Download, cleaning, splits, models, adaptive monitor, selection, reproduction check |
| `sim/` | Simulator, replay and our own robot policy (runs in WSL) |
| `serving/` | FastAPI service, Docker image, dashboard |
| `reports/` | Figures, tables, data card, selection memo (made by scripts, never typed by hand) |
| `tests/` | Unit, leakage, split and freeze tests |

## 14. Data

| | RoboMimic Can MG (simulator) | ArmNetBench v0.1 (real arm) |
|---|---|---|
| Robot | Simulated Franka arm picking up a can | Real low-cost SO-101 arm, 8 tasks |
| Attempts | 3,900: 13 snapshots of one learning policy, 300 each | 2,499 recorded; 2,047 kept after removing 400 human demonstrations and 52 "suboptimal" attempts |
| Used | Checkpoints 7 to 12 (0 to 6 almost never succeed) | All 7 robot policies |
| Sensors | Robot state and the can's position (stands in for a camera) | 6 joint positions and 6 joint commands at 20 Hz; no object position |
| Role | The only data with object position: is tracking worth its cost? | The headline real-life result |
| Source | `amandlek/robomimic` on Hugging Face (recorded in a simulator by its authors) | `armnet/armnetbench_v01_lerobot_so101` on Hugging Face |

No new simulator data is used for training or offline testing; the live simulator only runs the frozen monitor in the
closed-loop stop-and-retry test. Cleaning steps with counts: `reports/eda/cleaning_log.csv`; quality checks:
`reports/eda/quality_checks.csv`.

## 15. Who did what

All three of us worked on every stage, reviewed each other's pull requests, and made the main decisions together (the
analysis plan and the selection memo, signed by all three). Main ownership:

**Abdallah Makke**
- Repository setup: structure, pinned requirements, the data download script (real arm and simulator, with the human
  demonstrations), the simulator replay script and pinned simulator versions
- Simulator robot policy: BC-RNN training config and the trained policy (committed so teammates can run the closed
  loop); the reset fix that matches robomimic's own rollout (6/20 to 16/20 picks on tuning seeds); disturbances frozen
  as none before any comparison run
- Real-arm ML model: gradient-boosted trees (M3) with SHAP; from the SHAP results, the 8 gripper features (E21);
  per-robot normalisation (E20), majority vote (E22) and the ten-attempt setup (E23), each reported though they did not
  help; the freeze script for `M3_gbt_grip`; reported the calibrated-risk-above-1 bug
- Serving: the first version of the API (session, step and predict endpoints) serving the frozen model with its
  SHA-256 check; the end-to-end API check (10 real-arm attempts streamed step by step match the frozen model 10/10,
  invalid requests refused); the frozen model files committed so the API, Docker and tests work from a fresh clone
- Closed loop E3 setup (three dated plan notes, the loop pipeline and real-time checks, monitors re-fitted on our own
  policy as a labelled extra) and E25, the professor's question on why the Diffusion and SmolVLA robots are hard (own-
  robot data fixes both; rescaling does not)
- Lockbox and final results: the dated note moving the run to Nov 30 (agreed by all three), the one lockbox run and its
  results, the deployment-bar verdict, final recommendation and decision trace; the model card for the frozen model;
  the clean-machine reproduction checklist; reviewer material (8 lockbox cases runnable without the dataset, the
  sensor-dropout test, the operating envelope, the attempt walkthrough and the README demo video); reviews of teammates' pull requests

**Christia Daoud**
- Data cleaning and exploration of both datasets (removed the human demonstrations and "suboptimal" attempts; checked
  missing values, frame order, duplicates and sign flips), with the cleaning log and EDA figures
- The frozen train/test splits with SHA-256 fingerprints, the leave-one-task-out folds (E19) and the data card
- The shared feature module, the prediction-file format and the leakage tests (no reading past time T, no dependence on
  attempt length)
- Logistic regression and random forest with three class-balance options and calibration (the random forest is the
  frozen simulator model); the comparison table of all models and rules
- The adaptive monitor (cost-based, uncertainty-band and random gates at the same camera budget) and cost curves:
  learning curve (E7), detection test (E12), cost score (E17)
- Two calibration bugs found and fixed by cross-checking scripts, before the lockbox was opened
- The project plan and checklist; the analysis plan's dated notes (E4-E7, E13, E16, E24), each written before the
  experiment ran
- The pre-registered selection rules, the selection memo and the E24 comparison; the final freeze script
- The lockbox script (E1, E2, E17, E18), with a dry run and a once-only open enforced in code
- Leakage and shortcut checks (E5, E6), within-robot upper bound (E4), imperfect sensors (E13), failure types and case
  studies with per-sensor explanations of each alarm (E15), lead times (E16); the label check (watched and labelled the
  30 replay clips blind)
- The Docker image and its prediction check (5/5), speed checks (E14) and the end-to-end API check against the container
  (12/12)
- The clean-machine reproduction script and first runs (found and fixed a Windows bug in the data cleaning); closed-loop
  agreement check on the tuning seeds before the main run, and reproduction of 20 of its seeds on a second computer
  (identical results)
- First full README write-up and the final report; dashboard check on a clean copy (with a fix for video playback) and
  the backup demo video; reviews of teammates' pull requests

**Rasha Massoud**
- Problem evidence, cost model (10 : 1 : 0.2), deployment bar and their scoring code (`evaluation/costs.py`)
- First version of the analysis plan (E1-E18, Nov 24) and E3's dated note on fresh seeds
- Imperfect-sensor wrapper with its frozen settings and demo (used in E13), and an identical repeat of E13 on a second
  computer
- All non-ML rules (R0–R11, nearest success S1, decision tree T1), with task, no-task and unseen-task (E19) versions,
  including the deployed simulator rule (R11) and its freeze
- One-class (M4) and sequence (M5) models, searched and tested at every prediction time
- Stop-and-retry loop through the API, with disturbance hooks, the joint-space return home, the frozen loop monitors, the
  sensor-reading fix and the offline fallback estimate
- Main closed-loop run (E3, Task 08: 200 attempts for each of four setups), the stop-time measurement, the check of why no
  monitor alarmed, and the row-by-row check of Christia's rerun
- Independent rerun of E16 at the final stop time; review corrections to the E13 and E15 write-ups
- Label-check setup (sample, 30 blind clips, scoring) and the independent policy-guessing check (E6, with a random forest)
- The dashboard (videos, risk through the API, SHAP reasons, held-out scores)
- Serving: named monitors and the frozen full-sensor model in the API's sessions; torch pin for Python 3.13 and the package
  check in the reproduction script
- Nine test files for these parts, the guides (`models/RULES.md`, `models/M4_M5.md`, `evaluation/IMPERFECT_SENSORS.md`,
  `sim/STOP_AND_RETRY.md`, `dashboard/README.md`) and report sections (`reports/sections_rasha.md`)

Decisions and their reasons are recorded in the repository: `experiments/analysis_plan.md` (with dated notes) and
`reports/selection_memo.md`.

## 16. Sources

Problem and cost figures, all checked on Nov 24 2026 (details in `reports/problem/problem_evidence.md`): Mahler et al.,
Dex-Net 4.0, Science Robotics 2019; Kalashnikov et al., QT-Opt, CoRL 2018; Selvaraj, Uttini & Kuosmanen, arXiv 2611.03168,
2026 (ArmNetBench); Siemens/Senseye, The True Cost of Downtime 2024; Vorne Industries, Six Big Losses; Reising &
Montgomery, CCPS 2005 (EEMUA 191 alarm rates); VanCamp, Chemical Engineering 2016; Bond, Modern Materials Handling 2017.
Data: Mandlekar et al., RoboMimic; ArmNetBench v0.1.
