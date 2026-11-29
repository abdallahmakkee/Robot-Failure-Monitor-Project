# Report sections (Rasha): rules, M4/M5, stop-and-retry loop, dashboard

For Christia to paste into the report. Every number is copied from the file named next to it. All are **development**
results (lockbox not opened). Detection = share of failures caught; every row gives its false-alarm rate beside it.

## Non-ML rules

Source: `reports/rules/summary.md`; definitions in `models/RULES.md`.

- **What they are.** Thirteen checks an engineer could deploy today: timeout (R0), gripper fully shut (R1), gripper not
  closed in time (R2), arm not rising (R3), arm stalled (R4), gripper far from the can (R5), can not lifted (R6),
  task-progress schedule (R7), any-of vote (R8), escalation to tracking (R9), tracking error (R10), command jitter
  (R11), distance to the nearest success (S1); plus a depth 2-3 decision tree (T1), a learned rule. R5, R6, R7 and R9
  need the can's position, so they run in the simulator only; R10 runs on the real arm only.
- **How they are tuned.** Same folds, attempts, prediction times and nested procedure as the models: the setting and
  threshold come from validation folds inside the training folds, and the best rule is chosen on validation detection.
  On the real arm the rules get a threshold per task and the models get no task, so the comparison favours the rules.
- **Best rules at the headline times:**

| Setting | Best rule | Detection (test folds) | False alarms |
|---|---|---|---|
| Real arm, 5 s (10% target) | R1, gripper fully shut | 0.40 | 0.10 |
| Simulator, 2.25 s, cheap sensors (5% target) | R11, command jitter | 0.35 | 0.05 |
| Simulator, 2.25 s, full sensors (5% target) | R5, gripper far from the can | 0.39 | 0.05 |

- **Rules are tied to the robot.** On the real arm the winner is R1, in the simulator R11; at 5 s on the real arm R11
  has 0.24 validation detection against R1's 0.39.
- **A task the rule has not seen costs a lot (E19).** On an unseen task R1 at 5 s gives 0.29 detection with 0.22 false
  alarms, against 0.40 with 0.10 when the task's own thresholds are known.
- **The timeout (R0) catches nothing at the early checks** (0.00 everywhere): no attempt is late yet. It is the
  realistic alternative in the closed loop, where it acts at step 131 (6.55 s).

## M4 one-class and M5 sequence models

Source: `reports/task04/summary.md`; method in `models/M4_M5.md`.

- **M4** learns successes only (isolation forest, nearest successes or Mahalanobis distance, chosen by the search).
  **M5** reads the raw first T seconds (1D-CNN or GRU). Both get the same folds and 30 trials as the other models.
- **At the headline times neither clearly beats the best rule:**

| Setting | M4 detection (false alarms) | M5 detection (false alarms) | M4 minus best rule (95% interval) | M5 minus best rule (95% interval) |
|---|---|---|---|---|
| Real arm, 5 s | 0.29 (0.10) | 0.36 (0.08) | vs R1: -0.11 (-0.15 to -0.07) | vs R1: -0.04 (-0.08 to 0.00) |
| Simulator, 2.25 s, cheap | 0.24 (0.04) | 0.39 (0.05) | vs R11: -0.10 (-0.15 to -0.05) | vs R11: +0.04 (-0.01 to +0.10) |
| Simulator, 2.25 s, full | 0.30 (0.03) | 0.40 (0.08) | vs R5: -0.09 (-0.12 to -0.05) | vs R5: +0.01 (-0.04 to +0.06) |

- **Does the order of the steps help? Later, yes.** M5 clearly beats the best rule at 3 s in the simulator (cheap +0.07,
  +0.02 to +0.12; full +0.10, +0.06 to +0.15) and at 6 and 8 s on the real arm (+0.17, +0.13 to +0.21; +0.10, +0.06 to
  +0.14). These times are not the headline, and a later alarm leaves less time to stop. At 4 s on the real arm S1 beats it.
- **Does learning only "normal" help? Very early, a little.** M4 beats the best rule at 0.75 s (cheap +0.07, full +0.04)
  and 1.5 s (cheap +0.10, full +0.06) in the simulator and at 2 s on the real arm (+0.04), where detection is still only
  0.09 to 0.30. It loses at every headline time.
- **Consequence.** By R5 of the memo the simulator's cheap sensors deploy R11. M5 is the chosen ML model there, reported
  but not frozen (team decision, Nov 28).

## Stop-and-retry loop

Source: `sim/STOP_AND_RETRY.md`, `configs/frozen_model.json`, E3 third note in `experiments/analysis_plan.md`.

- **What it does.** Our own policy picks the can in the simulator and calls the API at every step (20 per second). On an
  alarm the arm stops, returns to its start pose and retries, at most twice; a third alarm calls a person. The can is not
  put back, so a retry starts from the scene as it is.
- **Setups, same seeds for each:** no monitor; timeout at step 131; R11 at step 45 (headline); frozen M2_rf with full
  sensors at step 45.
- **R11 as frozen:** arm commands, first difference, last 20 steps; threshold 0.4082 (5% false alarms on development
  successes); validation detection 0.3251. The loop refuses any other R11, and any
  M2_rf file whose SHA-256 is not the frozen one.
- **Two faults found and fixed before any comparison:** reading the sensors changed the policy's next observation, so the
  same seed gave different runs; and driving the gripper straight home left the arm stuck at the elbow's joint limit in 3
  to 4 of 18 test stops. The return is now a joint move, which reached home in all 18.
- **Pipeline check before the run (Nov 29, seeds 9000-9019, tuning seeds, compares nothing), with Abdallah's reset fix:**
  our policy picks 16 of 20 with no monitor (6 of 20 before the fix).

### Results (Task 08 run)

Source: `reports/closed_loop/stop_and_retry_s3003_n200.md` and `.csv`; plot `stop_and_retry_s3003_n200_time.png`. Run once
on Nov 29: fresh seeds 3003-3202, 200 attempts per setup, no disturbance. Windows 11, Python 3.12, same simulator package
versions as the team's (theirs: WSL, Python 3.10). Seeds 3000-3002 were dropped before the run: pipeline checks had used them.

- **No monitor, R11 and M2_rf tie for the most picks per hour, because neither monitor ever raised an alarm.** This is not
  a win for the monitors: without an alarm they are the same as no monitor.

| Setup | Picks | Picks per hour (95% interval) | Minus no monitor (95% interval) | Failures stopped | False alarms |
|---|---|---|---|---|---|
| No monitor | 177 of 200 | 180.0 (134.9 to 257.4) | - | - | - |
| R11 (headline) | 177 of 200 | 180.0 (134.9 to 257.4) | 0.0 (0.0 to 0.0) | 0 of 23 | 0 of 177 |
| M2_rf, full sensors | 177 of 200 | 180.0 (134.9 to 257.4) | 0.0 (0.0 to 0.0) | 0 of 23 | 0 of 177 |
| Timeout, step 131 | 177 of 200 | 171.9 (125.7 to 245.1) | -8.1 (-27.8 to +10.0) | 23 of 23 | 12 of 177 (6.8%) |

- **The timeout is not clearly different.** It stopped every failure, but a retry rescued only 1 of the 23, and one
  attempt that would have picked was lost after three stops. Retries start from the scene as it is (the can is not put
  back), and 22 of the 23 failures failed all three tries.
- **The earlier extra (`reports/closed_loop/RESULT.md`) is a different test:** there the monitors were re-fitted on our
  policy, and an alarm started the next attempt with a new scene.
- **Stop time, measured:** median 1.9 s (95th percentile 3.35 s, longest 3.75 s) over 81 stops, no time limit hit. It
  replaces the provisional 2.9 s and the earlier 2.1 s. All 81 are timeout stops at step 131; a stop at step 45 was
  not measured in this run.
- **API:** 58,784 calls, median 4.2 ms, 99th percentile 19.8 ms, longest 170.7 ms (20 steps per second leave 50 ms, so the
  longest call was too slow). The run was not paced in real time.

### Why no alarm? (checks made after the run, on development recordings and tuning seeds only)

Source: `reports/closed_loop/why_no_alarm.md` and `.csv`; code `sim/why_no_alarm.py`. These checks explain the result and
change nothing in it.

- **The loop can raise alarms.** 32 development recordings (16 per monitor, half of which should alarm) were replayed
  through the live loop and the API: all 32 decisions equal the offline ones. A replay is not exact (M2_rf risks moved by
  up to 0.12), likely because the arm controller's inner state is not recorded. R11 reads only commands, matching to three
  decimals.
- **Sensors.** With the recorded state restored, the simulator's sensors reproduce the recorded readings; the can-to-gripper
  offset, which a restored state does not hold, follows one formula in the recordings and in the loop. During a run
  the loop reads slightly older values than the recordings hold; on seeds 9000-9019, fresh values change the M2_rf risk
  by at most 0.0024 and no decision.
- **Our policy moves unlike the training data.** On seeds 9000-9019 R11's score is 0.01 to 0.08 (threshold 0.41), while 95%
  of the 960 development recordings score above 0.13: our policy's commands are much smoother.
- **M2_rf does not separate these failures.** Its first-try risks are 0.59 to 0.82 (threshold 0.81): no alarm on the 4
  failures (0.63 to 0.79), one false alarm among the 16 successes.
- **Reading.** The frozen monitors did not transfer from the dataset's policies to ours, as a development-data monitor
  already had not on Nov 27 (analysis plan, E3 first note). It does not show that early warning fails on the policies the
  monitors were built for. No threshold is changed after seeing this.

### Repeat on a second computer

Christia ran seeds 3003-3022 (20 of the 200, all four setups) once on their own computer, from main with the same settings.

- **Same results.** All 80 attempt rows and all 3 stop rows are identical to the rows of the 200-seed run, and the API got
  the 4,994 calls expected for these seeds. Only the timings differ (Christia's API: median 3.3 ms, longest 74 ms).
- **What it shows.** 19 of 20 picks per setup; seed 3016 fails in all four (no alarm from R11 or M2_rf,
  stopped three times by the timeout). It shows that the loop repeats exactly on another computer. It is not new evidence about the monitors, and
  the other 180 seeds were not repeated.

### Lead time (E16 with the final stop time)

Source: `reports/e16/RESULT.md` and `saved.csv` (Christia's run; Rasha's rerun gives the same 18 result rows and 1,754 lead
times). The closed-loop run had no monitor alarm, so it gives no live lead time. These are development recordings, unseen
checkpoints, one check at 2.25 s. "In time" means at least 1.9 s between the alarm and the drop. False alarms are not in
E16: they are the same alarms on the 391 successes, from the saved prediction files.

| Monitor | Drops caught (of 178) | False alarms | In time, of the caught drops (95% interval) | In time, of all drops (95% interval) |
|---|---|---|---|---|
| R11, cheap (deployed) | 34 | 5.1% | 62% (44 to 76) | 11.8% (7.3 to 16.3) |
| M5, cheap (best ML) | 39 | 4.9% | 33% (18 to 49) | 7.3% (3.9 to 11.2) |
| M2_rf, full (deployed) | 29 | 7.2% | 55% (38 to 76) | 9.0% (5.1 to 14.0) |
| R5, full (best rule) | 32 | 4.9% | 31% (16 to 47) | 5.6% (2.2 to 9.6) |

- **The deployed monitors catch about 1 drop in 10 in time.** R11 and M2_rf are above the plan's 50% line, but
  their intervals reach below it; M5 and R5 are below it. Most drops are missed: 16% to 22% are caught at all.
- **Other failures.** "Never lifted" and "lifted, not placed" have no failure moment, so they leave 5.25 s to the attempt's
  end (an upper bound); all of those caught count as in time.
- **Two limits.** The 1.9 s was measured on timeout stops at step 131, not at step 45. The drop label is automatic: only 4
  of 10 watched "lifted then dropped" attempts were real drops (task 06), so these rows mix drops with other failures.

## Imperfect sensors

Source: `reports/e13/RESULT.md` and `results.csv` (E13; wrapper `evaluation/IMPERFECT_SENSORS.md`). Christia ran E13; Rasha
reran it on Nov 29 (Windows, Python 3.12): all 352 rows are identical.

- **What it tests.** Camera noise (10 mm, 5 degrees), 200 ms delay, 15% lost frames and small joint noise are added to the
  development attempts' test inputs only; the models are trained on clean data. Pass = at least 90% of the clean detection.
  These are task 03's forests on unseen checkpoints at 2.25 s, not the frozen file itself.
- **Passes, but with more false alarms.** Realistic setting, last frame held:

| Monitor | Detection, clean | False alarms, clean | Detection, faults | False alarms, faults | Faults / clean (95% interval) |
|---|---|---|---|---|---|
| Full sensors, always on | 0.46 | 7.2% | 0.50 | 9.7% | 1.09 (1.02 to 1.16) |
| Adaptive A1, 10% tracking | 0.42 | 7.4% | 0.42 | 8.2% | 1.00 (0.97 to 1.04) |
| Cheap only | 0.37 | 7.4% | 0.37 | 7.4% | 1.00 |

- **More detection is not better sensing.** Full sensors catch more with faults while they also alarm more often on
  successes (9.7%, target 5%), so the faults probably raise the risk of both.
- **The sweep (both fill modes).** Every setting passes. The lowest ratios are at 20 mm noise: 0.94 for A1 at 30% tracking
  (0.88 to 1.00), 0.97 for full sensors (0.89 to 1.04) and 0.96 for A1 at 10% (0.93 to 1.00). Three monitors (A1 at 30% and
  50%, full sensors) have an interval that reaches below 0.90 there, so the pass is not certain at 20 mm.
- **R11 is not affected.** It reads only the arm commands, and the faults touch the can's pose and the joint positions.
- **Not run in the closed loop.** M2_rf never alarmed there with perfect sensors, so faults could not show a loss, and the
  comparison seeds were used once. The adaptive gate A5 at its validation-chosen budget (0%) never uses the camera.

## Dashboard

Source: `dashboard/README.md`.

- **What it shows.** A real-arm attempt's two videos with the model's risk and threshold, the best rule's alarms, the
  alarm moment, and the sensors that raised the risk most (the model's own SHAP values). The outcome stays hidden until
  the video ends.
- **Two risk sources.** The deployed model through the API (readings streamed step by step), or the held-out evaluation
  scores. The deployed model was trained on the development attempts shown, so its risk on them is optimistic; the page
  says so.
- **One check.** The frozen model checks once, at 5 s. A held-out alarm at another time is explained at the 5 s check,
  and the page says so.
- **Commands:** `uvicorn serving.api:app --port 8000`, then `streamlit run dashboard/app.py`.
- **Limit.** Real arm only, and it replays recorded attempts; it has not been connected to a live robot.
