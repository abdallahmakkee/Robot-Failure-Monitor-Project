# E14: latency per step inside the Docker API (paced)

Run 2026-11-28 15:26 on Windows-11-10.0.26300-SP0, Intel64 Family 6 Model 183 Stepping 1, GenuineIntel; API http://127.0.0.1:8000, model M3_gbt_grip (frozen True), check at step(s) [100]. 30 development attempts x 100 steps, sent at 20 Hz like the robot.
Each time is the full HTTP round trip on the same laptop, so it is an upper bound on the prediction time. The one-off model load on the first prediction is excluded (warm-up attempt).

**FAIL: median above 10 ms; simplify the model or features.**

| Steps | n | median ms | 95th ms | 99th ms | max ms |
|---|---|---|---|---|---|
| all | 3000 | 45.47 | 50.10 | 53.99 | 85.46 |
| check steps (model runs) | 30 | 47.71 | 66.08 | 80.28 | 85.46 |
| other steps | 2970 | 45.44 | 50.08 | 53.51 | 82.40 |

![latency](e14_latency_paced.png)
