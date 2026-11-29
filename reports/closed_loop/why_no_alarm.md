# Why did no monitor alarm in the Task 08 run?

Checks made **after** the run; they change nothing in it, and no threshold was changed. Development recordings and tuning seeds 9000-9019 only (not the comparison seeds, not the lockbox). Code: `sim/why_no_alarm.py`.

## 1. Can the loop raise alarms? (development recordings replayed through the loop and the API)

| monitor | decisions equal to offline | alarms among them | largest risk change | largest reading change |
|---|---|---|---|---|
| rule_R11 | 16 of 16 | 8 | 0.000 | 3.91 |
| M2_rf_full | 16 of 16 | 8 | 0.116 | 2.63 |

Every alarm stopped the robot. A replay is not exact: only the recorded start state and commands are replayed (the likely cause is the arm controller's inner state, which is not recorded). R11 reads commands only.

## 2. Are the sensors the same as in the recordings?

Recorded states restored, fresh sensors against the recorded readings (8 recordings), largest difference: gripper position 0.00000; gripper opening 0.00000; joint angles 0.00000; joint velocities 0.00000; can position 0.00000.

The can-to-gripper offset is left out above: the simulator computes it from the can's previous position and the gripper's current pose, which a restored state does not hold. Gap (m) to that formula, median and largest: recordings 0.00000, 0.00000 (with the can's current position instead: 0.00005, 0.04494); loop 0.00000, 0.00000 (with the can's current position instead: 0.00006, 0.02779).

During a run the loop reads values sampled slightly earlier than the recordings' (median, largest difference from the simulator's true state): joint angle (rad) 0.0029, 0.0121; joint velocity (rad/s) 0.0213, 0.2828.

Our policy, seeds 9000-9019, M2_rf scored on fresh sensor values instead: the risk changes by at most 0.0024; decisions changed: 0 of 20. Runs repeated exactly: 20 of 20.

## 3. What do the monitors score on our policy? (first try, seeds 9000-9019)

| monitor | threshold | failures | successes | alarms on failures | false alarms | development recordings: 5th, 50th, 95th percentile |
|---|---|---|---|---|---|---|
| R11 | 0.408 | 0.012 to 0.053 | 0.011 to 0.075 | 0 of 4 | 0 of 16 | 0.134, 0.289, 0.505 |
| M2_rf | 0.814 | 0.632 to 0.786 | 0.589 to 0.815 | 0 of 4 | 1 of 16 | 0.025, 0.678, 0.914 |

Per seed: `why_no_alarm.csv`.
