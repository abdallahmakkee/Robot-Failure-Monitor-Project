# E25 part 3: the own-data fix with a frozen threshold (added Dec 3, exploratory)

Development data only; the lockbox is not read. Script: `scripts/e25_held_out_threshold.py`. Each robot's attempts are split 40% train / 30% calibration / 30% test (stratified by task and outcome, 10 splits). The threshold is set on the calibration part's successes (10% false alarms) and frozen; the test part is used only to score. Counts are summed over the 10 test parts (each attempt appears in several of them).

| Robot | Setup | Failures caught (test) | False alarms (test) | Spread of caught across splits |
|---|---|---|---|---|
| act | other 4 robots only | 456/760 (60%) | 30/220 (14%) | ±9 points |
| act | other 4 + 40% of this robot | 555/760 (73%) | 33/220 (15%) | ±9 points |
| act | rule R1 | 185/760 (24%) | 27/220 (12%) | ±10 points |
| diffusion | other 4 robots only | 120/560 (21%) | 19/140 (14%) | ±6 points |
| diffusion | other 4 + 40% of this robot | 266/560 (48%) | 10/140 (7%) | ±12 points |
| diffusion | rule R1 | 254/560 (45%) | 19/140 (14%) | ±17 points |
| pi0 | other 4 robots only | 189/430 (44%) | 23/250 (9%) | ±9 points |
| pi0 | other 4 + 40% of this robot | 218/430 (51%) | 27/250 (11%) | ±8 points |
| pi0 | rule R1 | 50/430 (12%) | 34/250 (14%) | ±10 points |
| pi0.5 | other 4 robots only | 167/370 (45%) | 28/340 (8%) | ±4 points |
| pi0.5 | other 4 + 40% of this robot | 122/370 (33%) | 21/340 (6%) | ±11 points |
| pi0.5 | rule R1 | 54/370 (15%) | 39/340 (11%) | ±6 points |
| smolvla | other 4 robots only | 278/830 (33%) | 20/140 (14%) | ±17 points |
| smolvla | other 4 + 40% of this robot | 524/830 (63%) | 23/140 (16%) | ±25 points |
| smolvla | rule R1 | 332/830 (40%) | 30/140 (21%) | ±12 points |
