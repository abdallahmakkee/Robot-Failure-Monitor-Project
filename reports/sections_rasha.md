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
- **Pipeline check (Nov 29, seeds 9000-9019, tuning seeds, compares nothing), with Abdallah's reset fix:** our policy
  picks 16 of 20 with no monitor (6 of 20 before the fix). 13 stops on 5 seeds (all timeout stops), all reached home, no
  time limit hit; stop time median 2.9 s (1.4 to 3.85 s); API 4.7 ms median, 23.1 ms at the 99th percentile (limit 50 ms).
  **Provisional, and it replaces the earlier 2.1 s**, which was measured before the fix.

*TODO after the Task 08 run:* picks per hour per setup with paired intervals, false alarms with every detection, the
final median stop time, the case studies. The setup with the most picks per hour is stated first, whichever it is.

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
