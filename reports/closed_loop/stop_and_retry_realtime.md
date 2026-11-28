# Stop-and-retry loop, run `realtime` (simulator)

Policy: `experiments/results/bc_rnn_can_ph/bc_rnn_can_ph/20261125092839/models/model_epoch_350_low_dim_v15_success_0.68.pth`. 3 attempts per setup, seeds 3000..3002, the same for every setup. Up to 2 retries; horizon 400 steps per try; manual reset 90 s; timeout (R0) at step 131. Monitors frozen on development data. Run time 2.6 min.

## Successful picks per hour

| setup | attempts | picks | picks_per_hour | ci_low | ci_high | stops | retries_that_picked | person_called_after_3_stops | manual_resets | stopped_would_fail_alone | stopped_would_succeed_alone | failures_alone_rescued |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen_model | 3 | 2 | 59.33 | 0.00 | 660.55 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| none | 3 | 2 | 59.45 | 0.00 | 666.67 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| rule_R11 | 3 | 2 | 59.33 | 0.00 | 660.55 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| timeout | 3 | 2 | 55.71 | 0.00 | 666.67 | 3 | 0 | 1 | 1 | 1 | 0 | 0 |


## Paired differences (same seeds)

| comparison | difference | ci_low | ci_high | verdict |
|---|---|---|---|---|
| frozen_model - none | -0.12 | -21.41 | 0.00 | no clear difference |
| rule_R11 - none | -0.12 | -21.41 | 0.00 | no clear difference |
| timeout - none | -3.75 | -3.77 | 0.00 | no clear difference |
| frozen_model - rule_R11 | 0.00 | 0.00 | 0.00 | no clear difference |
| frozen_model - timeout | 3.63 | -21.41 | 3.72 | no clear difference |
| rule_R11 - timeout | 3.63 | -21.41 | 3.72 | no clear difference |


## Where the time went (hours, all attempts of each setup)

| setup | successful cycles | stops that saved a pick | needless stops (would have picked alone) | failures needing a person |
|---|---|---|---|---|
| frozen_model | 0.00 | 0.00 | 0.00 | 0.03 |
| none | 0.00 | 0.00 | 0.00 | 0.03 |
| rule_R11 | 0.00 | 0.00 | 0.00 | 0.03 |
| timeout | 0.00 | 0.00 | 0.00 | 0.03 |


Plot: `stop_and_retry_realtime_time.png`.


Disturbances: **not frozen** (pipeline check only), settings sha256 `7b61dfd2623f`. Paced at 20 Hz wall clock: yes.


## Measured stop time (simulated seconds): hold until still, then back home

| phase | count | 50% | 95% | max |
|---|---|---|---|---|
| stop_s | 3.00 | 0.20 | 0.56 | 0.60 |
| home_s | 3.00 | 2.50 | 2.86 | 2.90 |
| total_s | 3.00 | 2.65 | 3.42 | 3.50 |


Caps hit: hold 0, return home 0 (of 3 stops).


API round trip per step (1254 calls): median 8.1 ms, 99th percentile 17.9 ms, max 71.4 ms (20 Hz leaves 50 ms per step).
