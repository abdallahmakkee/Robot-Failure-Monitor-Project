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
