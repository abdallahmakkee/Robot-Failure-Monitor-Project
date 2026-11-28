# E14: latency per step inside the Docker API (burst)

Run 2026-11-28 15:23 on Windows-11-10.0.26300-SP0, Intel64 Family 6 Model 183 Stepping 1, GenuineIntel; API http://127.0.0.1:8000, model M3_gbt_grip (frozen True), check at step(s) [100]. 30 development attempts x 100 steps, sent back to back (worst case for queueing).
Each time is the full HTTP round trip on the same laptop, so it is an upper bound on the prediction time. The one-off model load on the first prediction is excluded (warm-up attempt).

**FAIL: median above 10 ms; simplify the model or features.**

| Steps | n | median ms | 95th ms | 99th ms | max ms |
|---|---|---|---|---|---|
| all | 3000 | 46.02 | 49.49 | 52.58 | 82.86 |
| check steps (model runs) | 30 | 61.49 | 75.75 | 80.82 | 82.86 |
| other steps | 2970 | 45.93 | 49.22 | 51.62 | 55.13 |

![latency](e14_latency_burst.png)
