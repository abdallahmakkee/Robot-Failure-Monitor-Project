# ESTIMATE (offline, not the live loop): picks per hour with stop-and-retry, `dataset_dev_check`

**PIPELINE CHECK ONLY: development attempts the monitors were fitted on (in-sample). Never report.**

960 recorded attempts (59.3% failures). Check at step 45 (2.25 s); timeout at step 131; up to 2 retries, assumed to succeed at the policy's base rate; stop time 2.0 s; manual reset 90 s. Frozen monitors, nothing fitted on these attempts.

| setup | picks_per_hour | ci_low | ci_high | minus_none | minus_none_ci_low | minus_none_ci_high | first_try_picks | first_try_unnoticed_failures | first_try_stops | stops_on_failures | stops_on_would_be_successes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 21.9 | 19.3 | 24.8 | 0.0 | 0.0 | 0.0 | 391 | 569 | 0 | 0 | 0 |
| timeout | 80.2 | 67.8 | 93.1 | 58.3 | 48.5 | 68.6 | 370 | 0 | 590 | 569 | 21 |
| rule_R11 | 29.6 | 25.6 | 33.8 | 7.6 | 5.9 | 9.6 | 372 | 384 | 204 | 185 | 19 |
| frozen_model | 35.7 | 31.0 | 40.9 | 13.8 | 11.3 | 16.7 | 386 | 318 | 256 | 251 | 5 |


The same for stop times of 0, 2 and 5 s: `offline_estimate_dataset_dev_check.csv`.
