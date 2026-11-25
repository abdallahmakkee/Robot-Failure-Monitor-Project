# Imperfect-sensor wrapper (Task 02, Rasha)

`evaluation/imperfect_sensors.py` makes the simulator's exact object state look like a real camera-based tracker.
It adds noise, a 100–300 ms delay and lost frames to the can pose of **existing recorded test attempts**; no new
attempts are created. Settings are frozen in [`configs/imperfect_sensors.json`](../configs/imperfect_sensors.json).
It is used in experiment E13 ([analysis plan](../experiments/analysis_plan.md)) and in the final robustness runs
(Task 08). The pass condition (plan, test 3): the adaptive monitor keeps at least 90% of its clean detection rate at
the realistic setting.

## What it does

| Imperfection | How | Realistic setting | Sweep |
|---|---|---|---|
| Position noise | Gaussian, per axis, on the can position | 10 mm | 0, 5, 10, 20 mm |
| Orientation noise | Random small rotation, per axis, on the can orientation | 5° | 0, 2.5, 5, 10° |
| Delay | At step t the monitor sees the frame captured at t − d; nothing before the first frame arrives | 200 ms (4 steps at 20 Hz) | 0, 100, 200, 300 ms |
| Lost frames | Bursts from a two-state Markov chain (as when the gripper hides the can) | 15% of frames, bursts of 3 frames (150 ms) on average | 0, 10, 15, 30% |
| Joint noise (cheap sensors) | Gaussian on joint positions only | 0.001 rad (0.06°) | 0, 0.001, 0.005, 0.01 rad |

- **Why these values.** The delay range is the plan's (100–300 ms). The other values are a sweep chosen by the team.
  We could not open an official camera accuracy specification (the datasheet sites were unreachable on 24 Nov).
  So no camera spec is cited, and the "realistic" point is the middle of each range rather than a measured
  value. The sweep shows where the monitor breaks, which matters more than the exact realistic point.
- **The can-to-gripper pose is recomputed, not noised separately.** A real robot gets the can pose from the camera
  (noisy, late) and its own gripper pose from its joints (exact, current), and combines the two.
    - The wrapper combines them exactly as robosuite 1.5.1 does, with the camera in place of the simulator's can
      sensor. Relative pose at step t = inverse(gripper pose at t) × (can pose reported at step t − 1).
    - So a late camera frame gives a relative pose that mixes an old can position with the current gripper. In
      the example figure, the gripper-to-can distance reads about 10 cm too large while the can is being lifted.
      Delay hurts most at the moment that matters.
- **Why "reported at step t − 1".** robosuite computes the relative-pose sensor before the can-pose sensor in each
  step, so it reads the previous step's cached can pose.
    - We checked this on all 3,900 recorded attempts. The formula reproduces every recorded relative pose from
      step 1 on, to within 0.0017 mm and about 0.1°. The same-step formula is off by up to 0.3 m when the can
      moves.
    - Copying it means a model trained on the clean recordings sees exactly those recordings when every fault is
      zero. So any drop in detection comes from the faults, not from a mismatch in how the input is built.
- **Paired and repeatable.** The random numbers depend only on (seed 490, attempt id). Every monitor sees the same
  corrupted attempts, so the comparison is paired. A sweep reuses the same draws, so 20 mm noise is exactly twice
  the 10 mm error on every step.

## How to use it

Offline (whole attempt, e.g. E13):

```python
from evaluation.imperfect_sensors import corrupt_attempt, load_settings

faults = load_settings("realistic")                      # or "clean", or sweep_settings() for the sweep
r = corrupt_attempt(obj, eef_pos, eef_quat, faults, attempt_id="demo_12", fill="nan")
r["obj"]           # (T, 14) object state the monitor sees; NaN where there is no value
r["fresh"]         # (T,) a new camera frame arrived at this step
r["has_value"]     # (T,) the can pose [7:14] is filled
r["has_relative"]  # (T,) the can-to-gripper pose [0:7] is filled (needs a value at the previous step)
r["age_steps"]     # (T,) how old the shown frame is (= delay when fresh)
```

- `fill="nan"`: steps without a new frame are empty, so the monitor must fall back to the cheap model or answer
  "not sure" (plan, section 11).
- `fill="hold"`: the last frame is repeated. Its relative pose is recomputed with the current gripper pose, which is
  what most trackers do. Report which mode was used. Run both if time allows.

Closed loop (one step at a time, Task 08). The output is identical to `corrupt_attempt` for the same id:

```python
from evaluation.imperfect_sensors import ImperfectCamera, load_settings

cam = ImperfectCamera(load_settings("realistic"), attempt_id="seed7_try1", fill="nan")
r = cam.step(true_obj, eef_pos, eef_quat)    # every control step; same keys as above, for one step
```

Rules for using it:

- Corrupt **test inputs only**. Models are trained on clean data, as the plan says.
- Corrupt the object state **before** computing features, using Abdallah's shared feature module, so features see
  only what a camera would give.
- Use the attempt's own id (e.g. `demo_12`) so the same attempt is corrupted the same way for every monitor.
- The prefix rule still holds. The output at step t uses only the true object state up to t − delay and the
  gripper pose up to t (tested).

## What it does not model

- **Errors that are correlated over time or with motion.** Noise is drawn fresh every frame. Real trackers may be
  biased for seconds, or worse when the can moves fast.
- **Changing latency.** The delay is fixed within an attempt; real latency varies from frame to frame.
- **Joint noise does not reach the gripper pose.** Joint noise is added to joint positions only. The end-effector
  pose and joint velocities stay exact, because recomputing forward kinematics needs the simulator.
- **The real arm (ArmNetBench).** It has no object state, so the wrapper applies to the simulator only.

## Found in the data: step 0's relative pose is invalid

In all 3,900 Can attempts, the recorded can-to-gripper pose at step 0 is junk: robosuite has no previous can pose
to use yet. The recorded gripper-to-can distance at step 0 is 0.98–1.06 m in every attempt. demo_1, for example,
reads 1.00 m at step 0 and 0.24 m at step 1. The wrapper returns NaN there.

**For the shared feature module (Abdallah):** do not use `object[0, 0:7]`. Start relative-pose features at step 1,
or recompute them from the can and gripper poses. The can pose itself (`object[:, 7:14]`) is fine at every step.

## Checks

- **Tests:** `tests/test_imperfect_sensors.py` has 16 tests, all passing with the pinned packages. They check
  that:
    - clean settings reproduce the input;
    - the delay shifts exactly and uses the current gripper;
    - lost-frame rate and burst length come out as set, and so does the noise size;
    - no future steps are used;
    - results are reproducible and independent of order;
    - streaming matches batch;
    - on the real Can file, clean settings rebuild the recorded object state from the can and gripper poses
      alone, which confirms the layout, the formula and the one-step lag.
- **Demo:** `python scripts/imperfect_sensors_demo.py` writes `reports/robustness/imperfect_sensors_check.csv` and
  `reports/robustness/imperfect_sensors_example.png`. The CSV covers all 3,900 attempts and every setting: frames
  lost, position and rotation error, and empty and stale steps at each prediction time. At the realistic setting
  it measures:
    - **15.0%** of frames lost (set: 15%);
    - median position error **15.4 mm**, as expected for 10 mm per axis (1.54 × 10);
    - median rotation error **7.7°**, as expected for 5° per axis;
    - shown frames about **4.4 steps (220 ms)** old on average in hold mode.
  Joint noise does not touch the camera output; its own test checks its size.
- **Packages:** the wrapper uses scipy for rotations. `requirements.txt` now pins `scipy==1.14.1`, which supports
  Python 3.10–3.13 and the pinned numpy 2.1.3. The newest scipy (1.18) needs Python 3.12 or newer, which would
  break the README's 3.11 promise.
