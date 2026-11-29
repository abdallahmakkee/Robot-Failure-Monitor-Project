# Stop-and-retry loop, run `s3003_n200` (simulator)

Policy: `models/policy/bc_rnn_can_ph_epoch350.pth`. 200 attempts per setup, seeds 3003..3202, the same for every setup. Up to 2 retries; horizon 400 steps per try; manual reset 90 s; timeout (R0) at step 131. Monitors frozen on development data. Run time 110.7 min.

## Successful picks per hour

| setup | attempts | picks | picks_per_hour | ci_low | ci_high | stops | retries_that_picked | person_called_after_3_stops | manual_resets | stopped_would_fail_alone | stopped_would_succeed_alone | failures_alone_rescued |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M2_rf_full | 200 | 177 | 180.02 | 134.87 | 257.40 | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| none | 200 | 177 | 180.02 | 134.87 | 257.40 | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| rule_R11 | 200 | 177 | 180.02 | 134.87 | 257.40 | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| timeout | 200 | 177 | 171.93 | 125.69 | 245.11 | 81 | 12 | 23 | 23 | 23 | 12 | 1 |


## Paired differences (same seeds)

| comparison | difference | ci_low | ci_high | verdict |
|---|---|---|---|---|
| M2_rf_full - none | 0.00 | 0.00 | 0.00 | no clear difference |
| rule_R11 - none | 0.00 | 0.00 | 0.00 | no clear difference |
| timeout - none | -8.09 | -27.75 | 9.95 | no clear difference |
| M2_rf_full - rule_R11 | 0.00 | 0.00 | 0.00 | no clear difference |
| M2_rf_full - timeout | 8.09 | -9.95 | 27.75 | no clear difference |
| rule_R11 - timeout | 8.09 | -9.95 | 27.75 | no clear difference |


## Where the time went (hours, all attempts of each setup)

| setup | successful cycles | stops that saved a pick | needless stops (would have picked alone) | failures needing a person |
|---|---|---|---|---|
| M2_rf_full | 0.28 | 0.00 | 0.00 | 0.70 |
| none | 0.28 | 0.00 | 0.00 | 0.70 |
| rule_R11 | 0.28 | 0.00 | 0.00 | 0.70 |
| timeout | 0.25 | 0.00 | 0.06 | 0.71 |


Plot: `stop_and_retry_s3003_n200_time.png`.


Disturbances: frozen, settings sha256 `40568e985b22`. Paced at 20 Hz wall clock: no (as fast as the simulator runs; the API is still asked at every step).


## Measured stop time (simulated seconds): hold until still, then back home

| phase | count | 50% | 95% | max |
|---|---|---|---|---|
| stop_s | 81.00 | 0.30 | 0.75 | 0.85 |
| home_s | 81.00 | 1.65 | 2.85 | 3.15 |
| total_s | 81.00 | 1.90 | 3.35 | 3.75 |


Caps hit: hold 0, return home 0 (of 81 stops).


API round trip per step (58784 calls): median 4.2 ms, 99th percentile 19.8 ms, max 170.7 ms (20 Hz leaves 50 ms per step).
