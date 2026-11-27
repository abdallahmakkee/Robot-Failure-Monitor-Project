# E3 closed loop: result (Nov 27, simulator, our own BC-RNN policy, epoch 350)

Run as written in the dated E3 note of Nov 27 (committed before any run). Code: sim/closed_loop.py; recordings:
sim/record_attempts.sh. Tables: picks_per_hour.csv, fit_crossval.csv, abort_time_sensitivity.csv.

## 1. Transfer check (100 attempts, seed 490): the dataset-trained monitor does not fit our policy
Our policy succeeds in 89 of 100 attempts. The monitor trained on the RoboMimic checkpoints catches 0 of 11 failures
at 2.25 s, and 7 of 11 at 3 s with 53% false alarms: our policy is slower (first success at step 87, median 114).

## 2. Monitors re-fitted on 1,000 of our policy's attempts (seeds 1000-1999, 14.1% failures), 5-fold cross-validation
| Check | ML (GBT) detection | R11 (best rule) detection | False alarms (both) |
|---|---|---|---|
| 2.25 s | 60% | 20% | 5% |
| 3 s | 72% | 20% | 5% |
| 4 s | 94% | 33% | 5% |
R0 (timeout) = stop if not done by step 132 (6.6 s), the step 95% of training successes are done by.

## 3. Loop on 500 fresh attempts (seeds 2000-2499, 13.0% failures): successful picks per hour [95% CI]
| Setup | Picks/hour | Failures caught | Needless stops | Manual resets |
|---|---|---|---|---|
| No monitor | 163 [137, 201] | 0 / 65 | 0 | 65 |
| R11 at 2.25 s | 166 [139, 206] | 7 | 26 | 58 |
| **ML at 2.25 s (primary)** | **252 [207, 315]** | 36 | 29 | 29 |
| ML at 3 s | 302 [249, 373] | 45 | 26 | 20 |
| ML at 4 s | 443 [379, 512] | 60 | 19 | 5 |
| **R0 timeout (6.6 s)** | **488 [463, 516]** | 65 | 19 | 0 |

Paired differences at 2.25 s: ML - none +90 [+58, +133]; ML - R11 +86 [+52, +131]; ML - R0 -236 [-272, -185].
At 4 s: ML - R0 -45 [-103, +15] (no clear difference).

## Verdict (outcomes fixed in E3)
- The ML monitor gives clearly more picks per hour than no monitor and than the best rule (R11) at every check time.
- It does **not** beat a well-set timeout (R0): at 2.25 s the timeout gives about twice the picks per hour; at 4 s
  they are level. E3's pre-written outcome applies: "monitor not above all three: do not deploy as the stop
  signal; say why".
- Why: in this cell, failures do no damage before the timeout (none of the 65 knocked the can off the table:
  35 never lifted it, 30 lifted it and put it down in the wrong place), and our policy's successes are consistent
  (95% done by 6.6 s). So a timeout catches every failure at little cost, while an early warning saves only a few
  seconds per caught failure and loses a pick on every needless stop. Early warning pays off when a failure, left
  running, causes damage or a reset before the usual finishing time; in this simulator it does not.
- Caveats: one simulated task and one policy; time model from configs/costs_and_bar.json (failure without a stop:
  20 s horizon + 90 s reset; stop: time so far + 2 s return, no reset); abort time 0-5 s does not change the order
  (abort_time_sensitivity.csv). The monitors were fitted on the same policy (the deployment case, easier than an
  unseen policy).
