# Stop-and-retry loop, run `check` (simulator)

Policy: `experiments/results/bc_rnn_can_ph/bc_rnn_can_ph/20261125092839/models/model_epoch_350_low_dim_v15_success_0.68.pth`. 2 attempts per setup, seeds 3000..3001, the same for every setup. Up to 2 retries; horizon 400 steps per try; manual reset 90 s; timeout (R0) at step 131. Monitors frozen on development data. Run time 1.5 min.

## Successful picks per hour

| setup | attempts | picks | picks_per_hour | ci_low | ci_high | stops | retries_that_picked | person_called_after_3_stops | manual_resets | stopped_would_fail_alone | stopped_would_succeed_alone | failures_alone_rescued |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen_model | 2 | 1 | 31.06 | 0.00 | 610.17 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| none | 2 | 1 | 31.11 | 0.00 | 631.58 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| rule_R11 | 2 | 1 | 31.06 | 0.00 | 610.17 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| timeout | 2 | 1 | 29.07 | 0.00 | 631.58 | 3 | 0 | 1 | 1 | 1 | 0 | 0 |


## Paired differences (same seeds)

| comparison | difference | ci_low | ci_high | verdict |
|---|---|---|---|---|
| frozen_model - none | -0.05 | -21.41 | 0.00 | no clear difference |
| rule_R11 - none | -0.05 | -21.41 | 0.00 | no clear difference |
| timeout - none | -2.05 | -2.05 | 0.00 | no clear difference |
| frozen_model - rule_R11 | 0.00 | 0.00 | 0.00 | no clear difference |
| frozen_model - timeout | 1.99 | -21.41 | 1.99 | no clear difference |
| rule_R11 - timeout | 1.99 | -21.41 | 1.99 | no clear difference |


## Where the time went (hours, all attempts of each setup)

| setup | successful cycles | stops that saved a pick | needless stops (would have picked alone) | failures needing a person |
|---|---|---|---|---|
| frozen_model | 0.00 | 0.00 | 0.00 | 0.03 |
| none | 0.00 | 0.00 | 0.00 | 0.03 |
| rule_R11 | 0.00 | 0.00 | 0.00 | 0.03 |
| timeout | 0.00 | 0.00 | 0.00 | 0.03 |


Plot: `stop_and_retry_check_time.png`.


Disturbances: **not frozen** (pipeline check only), settings sha256 `7b61dfd2623f`. Paced at 20 Hz wall clock: no (as fast as the simulator runs; the API is still asked at every step).


## Measured stop time (simulated seconds): hold until still, then back home

| phase | count | 50% | 95% | max |
|---|---|---|---|---|
| stop_s | 3.00 | 0.20 | 0.56 | 0.60 |
| home_s | 3.00 | 2.50 | 2.86 | 2.90 |
| total_s | 3.00 | 2.65 | 3.42 | 3.50 |


Caps hit: hold 0, return home 0 (of 3 stops).


API round trip per step (1036 calls): median 7.4 ms, 99th percentile 13.0 ms, max 18.1 ms (20 Hz leaves 50 ms per step).
