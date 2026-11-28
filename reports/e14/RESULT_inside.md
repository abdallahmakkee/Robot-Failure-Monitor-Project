# E14: latency per step inside the Docker API (inside)

Run 2026-11-28 13:33 on Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.41, CPU; API http://127.0.0.1:8000, model M3_gbt_grip (frozen True), check at step(s) [100]. 30 development attempts x 100 steps, sent back to back (worst case for queueing). Sent from inside the container (no port forwarding). TCP_NODELAY on.
Each time is the full HTTP round trip on the same laptop, so it is an upper bound on the prediction time. The one-off model load on the first prediction is excluded (warm-up attempt).

**PASS: 99th percentile under 10 ms.**

| Steps | n | median ms | 95th ms | 99th ms | max ms |
|---|---|---|---|---|---|
| all | 3000 | 1.02 | 1.49 | 3.00 | 7.05 |
| check steps (model runs) | 30 | 3.29 | 4.10 | 6.22 | 7.05 |
| other steps | 2970 | 1.02 | 1.46 | 1.72 | 3.59 |


