# Non-ML rules R0–R11, S1, T1 (Task 03, Rasha)

The checks a robot engineer would use today. ML has to beat the **best** of them, so each one is built and tuned
to be as strong as possible, with the same data, the same attempts, the same prediction times and the same
threshold procedure as the ML models.

- Code: [`models/rules.py`](rules.py).
- Runner: [`scripts/task03_rules.py`](../scripts/task03_rules.py).
- Summary: [`scripts/task03_rules_summary.py`](../scripts/task03_rules_summary.py), which writes
  `reports/rules/summary.md`.
- Tests: [`tests/test_rules.py`](../tests/test_rules.py).

## Common rules of the game

- **Inputs.** Only the shared prefix from `features.build.load_prefix`: the first T steps, the same channels the
  models get, and nothing after T. On the Can, cheap-tier rules use only the cheap channels. Object rules (R5–R7,
  R9) use the full tier. The real arm has the cheap tier only.
- **Rows.** Development attempts only. As in task 02, attempts that already finished by T are dropped. On the
  Can, that means attempts that already succeeded.
- **Score.** Every rule gives one number per attempt; higher means more likely to fail. An alarm fires when the
  score is above the threshold.
- **Folds.** The test fold is one held-out checkpoint (Can) or policy (real arm): `fold_unseen` in the frozen
  splits.
- **Tuning, nested, on training folds only:**
    1. Inside the training folds, one more group is left out at a time.
    2. Every setting in the rule's small grid is fitted on the rest and scored on the left-out group.
    3. The setting with the best validation detection at the primary false-alarm rate (Can 5%, real arm 10%) is
       kept, and the thresholds come from those validation scores.
    4. The rule is refitted on all training folds with that setting and scores the test fold once.

  This is the same nested procedure as Christia's task 02 models. The grids go from simple to complex, and the
  first setting wins ties.
- **Directions.** Signal rules (R1–R4, R10, R11) learn their direction on the training rows, as the plan says:
  if a signal points the wrong way on the training folds, it is reversed. The run info records it. Rules whose
  direction is part of the definition (R0, R5, R6, R7, R9) keep it fixed.
- **Thresholds.** `thr_fa05`, `thr_fa10`, `thr_fa20` and `thr_bar` (2.1%, from the deployment bar) are the
  lowest thresholds with at most that share of validation successes alarming.
    - Each is placed midway between two score values. So `score > thr` and `score >= thr` give the same alarms:
      the shared format says `>=` and task 02's code uses `>`.
    - If many successes share the top score (e.g. R0), no threshold can alarm within the budget, and the rule
      raises no alarms.
- **Real arm, task given (the plan).** Every rule gets the task: its thresholds are set per task, on that task's
  validation successes.
    - A task needs at least 10 validation successes for its own threshold. Otherwise the pooled threshold is used:
      always for "Push the Displayport cable", which has no successes.
    - S1 compares each attempt with successes of the same task.
- **`val_detection`** = detection on the pooled validation scores at the primary false-alarm rate, with the
  thresholds above (per task on the real arm). The comparison scripts use it to choose the best rule, never test
  results.
    - This differs slightly from task 02, which averages detection per validation group at that group's own
      threshold. Per-task thresholds need the pooled validation set (one policy has only 5–20 successes per task).
      It is the same for every rule, so the choice between rules is fair.

## The rules

Can numbers are in metres; real-arm joint readings are in degrees and the gripper is 0–100 (about 1 = closed,
about 31 = open, checked on the data). "Closed" (used by R2, R3, R4, R7, R9) has a separate definition for each
robot:

- **Can:** the gripper has opened (finger gap above 7 cm), then its gap dropped below the closing level.
- **Real arm:** the gripper has opened fully (reading of at least 12), then dropped by the closing share of its
  largest opening so far.
    - Some tasks start half open (about 9) and briefly close before opening fully. This early close is not
      counted as a grasp.
    - The opening differs by task, so the level is a share of the opening, not a fixed value.

| ID | Rule (plan wording) | Inputs | Formula: score, higher = fail | Tuned on training folds |
|---|---|---|---|---|
| R0 | Fixed timeout: alarm if the task is not done by the usual time | elapsed time | 1 for every attempt still running | nothing |
| R1 | Gripper closed almost fully shut: nothing between the fingers | gripper | minus the gap: last value, or smallest in the last 0.5 s | statistic; direction |
| R2 | Gripper not closed by the usual time | gripper | closed: minus seconds since closing; not closed: 1 + how open it is now, scaled 0–1 | closing level (Can 5.5–7 cm; real 30–70% of opening); direction |
| R3 | End-effector not rising after the gripper closed | gripper; Can: gripper height; real arm: shoulder-lift joint | minus the height gained since closing (0 if not closed): largest gain or gain at T | closing level; statistic; direction |
| R4 | Arm stalled: speed near zero for many steps before grasping | Can: gripper speed (m/s); real arm: speed of the 5 arm joints (deg/s) | longest stall before the grasp, in seconds | speed counted as stalled (Can 0.03–0.15 m/s; real 2–20 deg/s); direction |
| R5 | Gripper still far from the object | gripper-to-can distance (full) | distance: at T, smallest so far, or mean of the last 0.5 s | statistic |
| R6 | Object not lifted, or gripper still open | can height, gripper (full) | how unusual for a training success: can not lifted, gripper open, or either (the larger) | which part(s) |
| R7 | Task-progress schedule compared with typical successes | full: closed, gripper within 5 cm of the can, can lifted 2 cm | for each milestone, the share of training successes that reached it earlier (not reached yet counts as T); mean or maximum over milestones | mean or maximum |
| R8 | Any-of vote of the best cheap rules: what an integrator deploys today | the cheap rules R1–R4, R11 (real arm also R10) | each member put on one scale (how unusual for a training success); the vote alarms if any member does (the maximum) | number of members, 2 or 3; members ranked by training detection |
| R9 | Rule-based escalation: cheap rules decide, object state requested only in a fixed ambiguous state | cheap, plus object state only when asked | not ambiguous: the R8 score (2 or 3 members); ambiguous: the larger of "can not lifted" (R6) and "gripper far from can" (R5), same scale | R8's member count |
| R10 | Tracking error (real arm, added by the plan) | commands − joint readings | mean absolute error: arm joints, gripper or all; whole prefix or last second | joints; window; direction |
| R11 | Command jitter (added by the plan; also run on the Can) | commands (Can: policy actions; real arm: joint commands) | mean absolute change of the commands, first or second difference: arm or gripper; whole prefix or last second | part; difference order; window; direction |
| S1 | Distance (dynamic time warping) to the nearest successful training attempt | Can cheap: gripper position, finger gap; full: also can position and gripper-to-can distance; real arm: the 6 joint readings | DTW distance to the closest training success | nothing |
| T1 | Decision tree of depth 2–3 on the same features: a learned rule | the shared summary features (`build_features`, same as the ML models) | the leaf's failure share, scored as how unusual it is for the tree's own training successes | depth 2 or 3; minimum leaf 10 or 30; balanced class weights |

How each rule works in more detail:

- **R0 timeout.** Attempts that already finished are dropped at each prediction time (analysis plan). So every
  attempt still running is "not done yet", and a timeout cannot raise an alarm before the usual finishing time.
  Successes first finish at step 44 on the Can (median 75) and around 11 s on the real arm. R0 therefore catches
  nothing by 3 s (Can) or 8 s (real arm). It is kept as the reference for the closed-loop test (E3), where the
  timeout is the realistic alternative.
- **R2's "usual time" is the threshold.** With score = minus seconds since closing, an alarm at threshold −k means
  "not closed by T − k". Setting the threshold at a fixed false-alarm rate on successes picks the usual closing
  time.
    - Attempts that have not closed yet get a score above every closed attempt, ordered by how open the gripper
      is. A gripper that has started to close is nearer to grasping.
    - Without this ordering, the many not-yet-closed successes formed one tied block that no threshold could
      split, and R2 never alarmed.
- **R3 on the real arm.** There is no end-effector height there, so the shoulder-lift joint stands in for "rising"
  (it goes from about −98° at rest to about 0° when the arm is raised). Its direction is learned.
- **R6, R7, R8, R9 put their parts on one scale.** That scale is the share of training successes with a lower
  value: how unusual the attempt is for a success. It needs no extra settings and is fitted on training
  successes only.
- **R9's ambiguous state is fixed, not learned:** the gripper has closed (6.5 cm) but is not fully shut (gap
  above 1 cm).
    - Cheap sensors cannot tell whether the can is between the fingers or they stopped on something else, so only
      then is the object state requested.
    - The share of attempts that request it is reported in `reports/rules/summary.md` (tracking share).
- **S1 uses no fitted scaling.** All channels share physical units (metres, or degrees and gripper units), so
  nothing is fitted on the test fold.
    - Series are downsampled (Can 10 Hz, real arm 5 Hz) and use a Sakoe–Chiba band of 20% of the length. The
      distance is divided by the length.
    - An attempt is never compared with itself.
- **T1's scale.** A tree has at most 8 leaves, and each refit has slightly different leaf values. So a threshold
  set on one fit's validation scores can fall between the final fit's leaves.
    - Scoring each attempt by where it falls among the tree's own training successes puts every fit on one scale.
    - Setting T1's thresholds on the final tree's own training scores was tried instead. It raised no alarms at
      the fixed rates, and was dropped.
    - Even so, a tree can only alarm on whole leaves, so at strict false-alarm rates it can hit the budget only
      roughly.
- **R10 and R11** are the two cheap rules the plan adds for the real arm. R11 is also run on the Can, where the
  commands are the policy's actions.

### Which rules run where

| Dataset, tier | Rules |
|---|---|
| Can, cheap | R0, R1, R2, R3, R4, R8, R11, S1, T1 |
| Can, full | every cheap rule above (same scores: a full-sensor system can use them too), plus R5, R6, R7, R9, and S1 and T1 with the object channels |
| Real arm, cheap | R0, R1, R2, R3, R4, R8, R10, R11, S1, T1. R5–R7 and R9 need object state, which the real arm does not have (plan) |

### Real-arm versions

| Version | Folds | Task information | File |
|---|---|---|---|
| main | leave one policy out | thresholds per task (S1: same-task successes) | `reports/predictions/armnetbench_<rule>.csv` |
| notask | leave one policy out | one pooled threshold | `reports/predictions/rule_variants/armnetbench_<rule>_notask.csv` |
| unseen_task (E19) | leave one task out | one pooled threshold over the training tasks | `reports/predictions/rule_variants/armnetbench_<rule>_unseen_task.csv` |

Only the main version sits directly in `reports/predictions/`. The comparison scripts treat every R/S/T file
there as a candidate for the best rule, and the plan compares ML with the best rule **given the task**. `notask`
answers E11's question (how much the task helps the rules). `unseen_task` is the rule side of E19.

## Changes made during development (all on development data, before any lockbox use)

The first runs at one prediction time (Can step 45, real arm 5 s) showed three problems. Each was fixed and
applied to every time:

1. R2 never alarmed: its not-yet-closed attempts formed one tied block. They are now ordered by how open the
   gripper is.
2. T1 did not carry its thresholds over between fits (validation 0.29, test 0.00 on the Can at step 45). It is now
   scored against the tree's own training successes.
3. The scaling of R2's ordering first used the range over all attempts in the batch, so one attempt's score could
   depend on the others, including test attempts. It now uses a fixed scale (8 cm on the Can, 100 on the real
   arm). The test `test_score_uses_each_attempts_own_readings` guards this.

Two other changes were tried and reverted because they were weaker:

- R8 comparing members with same-task successes only;
- T1 thresholds from its training scores.

No rule was changed after the full run.

## Known limits

- The real-arm gripper and shoulder-lift readings are joint values, not object or end-effector state. R1–R3
  there are proxies, and their directions are learned.
- A tree (T1) and the timeout (R0) give few distinct scores, so they cannot hit every false-alarm rate exactly.
- R11 (command jitter) mostly reflects which policy is running. On a held-out policy its false alarms can be well
  above the target, which is the same policy shortcut warned about in the plan for ML.
