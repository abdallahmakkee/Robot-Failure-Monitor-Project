# E25: why the real-arm monitor struggles on Diffusion and SmolVLA (exploratory)

**Added Nov 29 at the doctor's request, after the development results were known. Exploratory: it explains the
per-robot results and changes nothing in the frozen model, the 5 s operating point or the headline.** Development
data only; the lockbox is not read. Script: `scripts/e25_robot_gaps.py` (tables: `per_robot_task.csv`,
`shap_by_robot.csv`).

How: each robot is scored by the same held-out model as in task 07 (GBT + gripper, 5 s, trained on the other 4
policies with that fold's saved settings). The rebuilt scores equal the saved task 07 predictions for every attempt.
Then: results per robot and task, SHAP contributions of each held-out model, and the raw sensor values.

## The problem, per robot (5 s, threshold set for 10% false alarms)

| Robot | Failures caught | False alarms | ROC-AUC |
|---|---|---|---|
| ACT | 50% | 9% | 0.80 |
| pi0 | 44% | 10% | 0.79 |
| pi0.5 | 45% | 10% | 0.76 |
| **Diffusion** | 67% | **32%** | 0.68 |
| **SmolVLA** | **28%** | 11% | 0.72 |

## Diffusion: false alarms come from tasks the other robots almost always fail

17 of Diffusion's 53 successes raise an alarm. **All 17 are on 3 tasks; on its other tasks it has 0 false alarms.**

| Task | Diffusion successes | False alarms | Failure rate of the other 4 robots on this task |
|---|---|---|---|
| Remove the small middle tool | 19 | **11 (58%)** | 73%, 90%, 86%, 97% |
| Eye drops on the shelf | 5 | **5 (100%)** | 100%, 24%, 30%, 93% |
| Remove the power cable | 2 | 1 (50%) | 40%, 53%, 30%, 63% |
| Ring, tool insert, eye drops basket | 27 | **0** | |

Diffusion is the only robot that is good at removing the small tool (63% success; the others succeed 3% to 27% of
the time). Trained on the other 4 robots, the model learned that the movements of this task look like failure. When
Diffusion does the same task successfully, it still looks like failure. This is the shortcut found in E6: the model
partly recognises the task and the policy from the first seconds and uses their usual outcome. On a robot whose
strengths differ from the training robots, the shortcut gives false alarms.

Diffusion's own gripper signal works as on the other robots (gripper tracking error in the last second: about -0.4 on
failures and -2.6 on successes). The problem is the task shortcut, not its sensors.

## SmolVLA: it squeezes the gripper differently, so the model's main signal disappears

The model's strongest signal is the gripper's tracking error, meaning how far the gripper is from where it was told to be.
On ACT, Diffusion, pi0 and pi0.5 it separates the outcomes clearly:

| Robot | Gripper error, failures | Gripper error, successes | Gripper position at 5 s, failures / successes |
|---|---|---|---|
| ACT | -0.4 | -1.9 | 6.6 / 5.9 |
| Diffusion | -0.4 | -2.6 | 4.4 / 5.9 |
| pi0 | -0.3 | -4.8 | 6.0 / 8.2 |
| pi0.5 | -1.2 | -4.1 | 6.0 / 8.4 |
| **SmolVLA** | **-2.0** | **-2.7** | **1.8** / 5.7 |

On the other robots, an empty gripper reaches its commanded position (error near 0) and a gripper holding an object
cannot (a negative error). **SmolVLA keeps commanding the gripper beyond where it can go even when it is empty: its
failed attempts have the gripper almost fully shut (1.8) and still show a "holding something" error (-2.0).** So
to the model, SmolVLA's failures look like successful grasps. SHAP agrees: on SmolVLA failures the gripper error
lowers the risk (-0.07) instead of raising it as on the other robots' failures (+0.11), and so do the arm's
tracking errors (SmolVLA's arm tracks its commands more closely than ACT and Diffusion).

This is also why the simple rule R1 ("gripper fully shut", threshold per task) catches 55% of SmolVLA's failures:
it reads the gripper position, which still shows the empty grasp (1.8 vs 5.7), not the tracking error.

Within a task, the model still ranks SmolVLA's attempts well (ROC-AUC 1.00 on eye drops shelf, 0.96 on small tool
removal, 0.91 on block stacking, 0.89 on tool insert), but all its scores are shifted down. So most failures stay below the shared
threshold: 1 of 56 caught on eye drops shelf, 1 of 28 on small tool removal.

## What it means

- **Two different causes.** Diffusion: the model relies on what usually happens in a task (a shortcut), which is wrong
  for a robot with different strengths. SmolVLA: the robot drives its gripper differently, so the main sensor signal
  means something else.
- **Neither can be fixed by waiting longer or by one threshold per robot.** Checked: from 5 to 8 s Diffusion's false
  alarms stay at 34% to 42%. With its own threshold at 10% false alarms, Diffusion's catch rate falls to 18%, below the
  rule's 41%.
- **What would fix them.** (1) Training data from the new robot. E4 shows ML's gain over the rule is larger within a
  known robot. (2) Gripper features measured relative to each robot's own empty-grasp behaviour, rather than the raw
  tracking error. (3) Fewer task and policy cues in the features (E6). (4) In deployment, compare the monitor with the
  rule on a new robot's first attempts and use whichever works better there.
- **Fixes already tested (both pre-registered, run before this analysis).** ROC-AUC at 5 s, development data:

  | Robot | Unseen robot (task 07) | Trained with the robot's own data (E4) | Per-robot rescaling, no labels (E20, GBT without gripper) | Rule R1 |
  |---|---|---|---|---|
  | Diffusion | 0.70 | **0.87** | 0.60 | 0.63 |
  | SmolVLA | 0.72 | **0.83** | 0.61 | 0.70 |

  Training with the robot's own attempts fixes both: the task shortcut and the gripper difference are learned. Rescaling
  each robot's sensors to its own typical range does not help (it lowers ROC-AUC). So the problem is what these robots do,
  not their sensor scale. For deployment: record and label some attempts on a new robot and retrain before relying on
  the monitor; until then, use whichever of the monitor and the rule works better on that robot. (E4 and task 07 use
  different models and folds; the comparison is indicative.)
- These are development results on 5 policies, 8 tasks and 5 to 60 attempts per robot and task. The task-level
  numbers (for example 5 of 5 on eye drops shelf) are small and indicative only.

## Part 2: adding some of the new robot's own attempts (`scripts/e25_own_data.py`)

Added Nov 29, exploratory, development data only. For each robot, its attempts are split in half (stratified by task
and outcome, 10 random splits). The test half is never trained on. Every setup is scored on the same test half with
task 07's saved settings for that robot's fold (nothing tuned). "Caught" = failures caught when the threshold gives
10% false alarms on the test half's successes. This is the same yardstick for every setup and for the rule, but the
threshold is set on the test attempts themselves, so it is an "if the threshold were set right" number. It is not
comparable to the headline's held-out thresholds.

**Failures caught at 10% false alarms** (mean of 10 splits; spread across splits about ±3 to ±14 points)

| Robot | Other 4 robots only (new robot) | + 25% of this robot | + 50% of this robot | This robot's 50% only | Rule R1 |
|---|---|---|---|---|---|
| ACT | 56% | 69% | **70%** | 63% | 26% |
| **Diffusion** | 19% | 44% | **63%** | 35% | 29% |
| pi0 | 43% | 43% | 44% | cannot train* | 10% |
| pi0.5 | 46% | 41% | 42% | 46% | 13% |
| **SmolVLA** | 31% | 60% | **67%** | cannot train* | 33% |

**ROC-AUC**

| Robot | Other 4 only | + 25% | + 50% | This robot's 50% only | Rule R1 |
|---|---|---|---|---|---|
| ACT | 0.81 | 0.88 | 0.89 | 0.86 | 0.57 |
| Diffusion | 0.67 | 0.80 | 0.85 | 0.78 | 0.63 |
| pi0 | 0.77 | 0.79 | 0.79 | cannot train* | 0.50 |
| pi0.5 | 0.76 | 0.75 | 0.76 | 0.74 | 0.53 |
| SmolVLA | 0.72 | 0.84 | 0.85 | cannot train* | 0.70 |

\* The saved settings need at least 49 (pi0) or 27 (SmolVLA) attempts per tree leaf. Half of one robot is too little
for that after balancing (SmolVLA's half has 22 successes), so the model cannot make a single split and gives every
attempt the same score. These runs are shown as missing, not as 0. The same limit may partly explain pi0's lower
own-data result in E4.

What it shows:
- **Combining is best.** The other robots' data plus some of the new robot's gives the highest result on every
  robot except pi0.5, which stays about the same.
- **It fixes the two problem robots.** Diffusion goes from catching 19% to 63% (ROC-AUC 0.67 to 0.85), and SmolVLA
  from 31% to 67% (0.72 to 0.85). Both end up far above the rule (29% and 33%).
- **A quarter of the robot's attempts already gives most of the gain on SmolVLA** (31% to 60%). Diffusion
  keeps improving up to the half (44% to 63%). That is about 30 to 80 labelled attempts per robot here (8 tasks).
- **Own data alone is worse than combined.** Diffusion gets 35% alone vs 63% combined, and ACT 63% vs 70%. The other robots'
  data is still useful.
- pi0 and pi0.5 gain little: the model already transfers well to them (pi0 and pi0.5 are similar policies).

## Part 3: the same fix with a frozen threshold (added Dec 3, `scripts/e25_held_out_threshold.py`)

Added after a review pointed out that part 2's "failures caught" set the threshold on the test half's own successes.
Exploratory, development data only, nothing tuned (task 07's saved settings per fold). Each robot's attempts are split
40% train / 30% calibration / 30% test, stratified by task and outcome, 10 splits. The threshold is set on the
calibration part's successes at 10% false alarms and frozen; the test part is used only to score. Full table:
`RESULT_part3.md`, rows: `held_out_threshold.csv`.

| Robot | New robot (other 4 only) | + 40% of this robot | Rule R1 |
|---|---|---|---|
| Diffusion | 21% caught, 14% false alarms | **48%**, 7% | 45%, 14% |
| SmolVLA | 33%, 14% | **63%**, 16% | 40%, 21% |
| ACT | 60%, 14% | 73%, 15% | 24%, 12% |
| pi0 | 44%, 9% | 51%, 11% | 12%, 14% |
| pi0.5 | 45%, 8% | 33%, 6% | 15%, 11% |

What it shows:
- **The fix holds with a frozen threshold, but it is smaller than part 2 suggested** (Diffusion 48% instead of 63%,
  SmolVLA 63% instead of 67%). False alarms on the test parts stay near the 10% target (6-16%).
- **What remains:** Diffusion still misses about half of its failures and only matches the rule (48% vs 45%, spreads
  of 12 and 17 points across splits); SmolVLA misses about a third. pi0.5 gets worse with its own data, so the gain must
  be checked on each robot.
- **When a person must act:** on a new robot, an operator confirms each alarm, and the monitor is compared with the rule
  on that robot's own calibration attempts before either is trusted.
- **Why pi0.5 gets worse: not established (hypothesis only, corrected Dec 4).** What is measured: its ranking of
  attempts does not change (mean ROC-AUC over the 10 test parts 0.79 with the other 4 robots only, 0.77 with 40% of
  its own attempts; `auc` column of `held_out_threshold.csv`), while failures caught (45% to 33%) and false alarms
  (8% to 6%) both fall, so the test parts land at a stricter operating point than the 10% target. An earlier version
  said the threshold "moved up"; that was wrong: the mean saved threshold falls slightly (0.722 to 0.697), and
  thresholds of two different fitted models are not comparable anyway. One possible reason, not tested: the threshold
  is set from about 34 calibration successes per split (failures caught vary from 5 to 18 of 37 across splits).
  pi0.5 already transferred well when unseen, so its own data had little to add. Diffusion and SmolVLA differ: their
  ranking improves (ROC-AUC 0.70 to 0.85 and 0.74 to 0.86).
