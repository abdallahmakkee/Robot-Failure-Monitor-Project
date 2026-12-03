# Data card: frozen splits

Made by `scripts/make_splits.py` from the task 01 cleaned lists. Nothing in this card is typed by hand. Random seed 490 (configs/costs_and_bar.json). Do not change the split files after the sign-off: `tests/test_splits.py` fails if their checksums change.

## Simulator: RoboMimic Can MG (recorded in a simulator by the RoboMimic authors)

- 3,900 attempts, 13 checkpoints of one learning policy (0-based numbering, 300 each), 150 steps (7.5 s) at 20 Hz.
- Checkpoints 0 to 6 are excluded: 0 to 3 successes in 300 each, so they cannot teach the monitor anything and would make it look good just for spotting a robot that never lifts the can.
- Lockbox: whole checkpoints [8, 11] (one weak, one strong robot) plus 20% of each development checkpoint, drawn within checkpoint and outcome. Opened once, on Nov 30 (moved from Dec 1 by a dated note in the analysis plan).
- Development: the remaining attempts of checkpoints 7, 9, 10, 12; models are compared by leaving one checkpoint out.

| split | attempts | successes | failures | success_rate |
|---|---|---|---|---|
| dev | 960 | 391 | 569 | 0.407 |
| excluded | 2100 | 3 | 2097 | 0.001 |
| lockbox | 840 | 324 | 516 | 0.386 |

| checkpoint | split | attempts | successes | failures | success_rate |
|---|---|---|---|---|---|
| 7 | dev | 240 | 19 | 221 | 0.079 |
| 7 | lockbox | 60 | 5 | 55 | 0.083 |
| 8 | lockbox | 300 | 31 | 269 | 0.103 |
| 9 | dev | 240 | 104 | 136 | 0.433 |
| 9 | lockbox | 60 | 26 | 34 | 0.433 |
| 10 | dev | 240 | 106 | 134 | 0.442 |
| 10 | lockbox | 60 | 26 | 34 | 0.433 |
| 11 | lockbox | 300 | 195 | 105 | 0.65 |
| 12 | dev | 240 | 162 | 78 | 0.675 |
| 12 | lockbox | 60 | 41 | 19 | 0.683 |

## Real arm: ArmNetBench v0.1 (SO-101)

- 2,499 recorded episodes; task 01 removed 400 teleoperated human demonstrations and 52 'suboptimal' attempts, leaving 2,047 robot-policy attempts from 7 policies on 8 tasks, 20 Hz.
- Attempt length gives the outcome away (failures run until stopped), so every model sees fixed early prefixes only.
- The 'Push the Displayport cable' task has no successes: no per-task threshold or false-alarm rate there.
- Lockbox: 2 whole policies, ['molmoact2', 'grootn1.7']. Rule, fixed before any model exists: rank the policies by success rate; among those with at least 15 successes and 15 failures, draw one at random from the weaker half and one from the stronger half (seed above). Opened once, on Nov 30 (moved from Dec 1 by a dated note in the analysis plan).
- Development: the other 5 policies; models are compared by leaving one policy out.

| policy_type | attempts | successes | failures | success_rate | half | eligible | lockbox |
|---|---|---|---|---|---|---|---|
| smolvla | 319 | 45 | 274 | 0.141 | weaker | True | False |
| molmoact2 | 473 | 71 | 402 | 0.15 | weaker | True | True |
| act | 321 | 67 | 254 | 0.209 | weaker | True | False |
| diffusion | 237 | 53 | 184 | 0.224 | middle | True | False |
| grootn1.7 | 228 | 83 | 145 | 0.364 | stronger | True | True |
| pi0 | 234 | 87 | 147 | 0.372 | stronger | True | False |
| pi0.5 | 235 | 109 | 126 | 0.464 | stronger | True | False |

| split | attempts | successes | failures | success_rate |
|---|---|---|---|---|
| dev | 1346 | 361 | 985 | 0.268 |
| lockbox | 701 | 154 | 547 | 0.22 |

| task | split | attempts | successes | failures | success_rate |
|---|---|---|---|---|---|
| Insert the colourful ring into the central wooden peg | dev | 165 | 58 | 107 | 0.352 |
| Insert the colourful ring into the central wooden peg | lockbox | 90 | 24 | 66 | 0.267 |
| Insert the missing tool into the empty slot on the toolbox | dev | 181 | 44 | 137 | 0.243 |
| Insert the missing tool into the empty slot on the toolbox | lockbox | 76 | 10 | 66 | 0.132 |
| Push the Displayport cable into the cable holder on the white block | dev | 180 | 0 | 180 | 0.0 |
| Push the Displayport cable into the cable holder on the white block | lockbox | 90 | 0 | 90 | 0.0 |
| Put the eye drops into the basket | dev | 150 | 80 | 70 | 0.533 |
| Put the eye drops into the basket | lockbox | 90 | 40 | 50 | 0.444 |
| Put the eye drops on the shelf | dev | 209 | 52 | 157 | 0.249 |
| Put the eye drops on the shelf | lockbox | 90 | 27 | 63 | 0.3 |
| Remove the power cable from cable holder | dev | 150 | 66 | 84 | 0.44 |
| Remove the power cable from cable holder | lockbox | 90 | 27 | 63 | 0.3 |
| Remove the small middle tool (3/8 Extension Bar 75mm) from the toolbox | dev | 146 | 35 | 111 | 0.24 |
| Remove the small middle tool (3/8 Extension Bar 75mm) from the toolbox | lockbox | 85 | 15 | 70 | 0.176 |
| Stack the colouful blocks on top of each other | dev | 165 | 26 | 139 | 0.158 |
| Stack the colouful blocks on top of each other | lockbox | 90 | 11 | 79 | 0.122 |

## Fold columns

- `fold_unseen`: the held-out checkpoint or policy (main protocol, development rows only).
- `fold_task` (real arm only): the held-out task for leave-one-task-out (E19), development rows only. Added Nov 25 at Abdallah's request; it adds a column and changes no row's split. What each task's fold can measure:
- `Push the Displayport cable into the cable holder on the white block`: 0 successes in development (180 failures), so this fold measures detection only; it has no successes to raise a false alarm on.
- `fold_within_s0..s2`: 5-fold stratified folds inside each checkpoint or policy with at least 15 of each outcome, three seeds (E4 within-policy upper bound). Empty where a group is too small.

## Limitations of the split

- Real arm: the lockbox holds 701 of 2,047 attempts (34%). It takes 2 whole policies of 7, and one of them, molmoact2, is the largest policy (473 attempts). Development keeps 5 policies, so leave-one-policy-out has only 5 folds and the development intervals are wide.
- Simulator: the lockbox holds 840 of the 1,800 attempts of checkpoints 7 to 12 (47%): 2 whole checkpoints plus 20% of the other four.
- Kept as built (team decision, Nov 27): the split was frozen and fingerprinted before any result, and resizing it after seeing development results would break that freeze. A smaller lockbox would leave more development data but give a weaker final test.

## Checksums (SHA-256)

- `robomimic_splits.csv`: `e5c548424e8c192f7b89c0b658f2e07d50be937f7da721e685d3273d1450eedc`
- `armnetbench_splits.csv`: `586aca68f90d39e19b11867adaf8ec64b10372a2d92de5d5ca5291cbc64d5f2d`

Checked by: Abdallah (Nov 25: rebuilt identical files, tests pass; PR #4 merged Nov 26).