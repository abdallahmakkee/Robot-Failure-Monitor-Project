# E14: latency per step inside the Docker API (summary)

Run by Christia, 2026-11-28, Windows 11 laptop, Docker Desktop, image `robot-monitor` from the final freeze
(real arm: frozen M3_gbt_grip, one check at 5 s = step 100). 30 development attempts x 100 steps, sent one step at a
time with POST /session/{id}/step; every time is the full HTTP round trip. Script: `scripts/e14_latency.py`.

**Verdict (pre-registered rule): PASS. Inside the container the 99th percentile is 3.0 ms (median 1.0 ms); the step
where the model runs takes 3.3 ms median, 6.2 ms 99th, 7.1 ms worst. All under 10 ms.**

| Where the request comes from | median ms | 99th ms | check steps, median ms | file |
|---|---|---|---|---|
| Inside the container (the E14 question) | 1.02 | 3.00 | 3.29 | `RESULT_inside.md` |
| Windows host through Docker Desktop's port mapping, TCP_NODELAY on | 44.14 | 52.61 | 47.57 | `RESULT_host.md` |
| Windows host, first run, back to back | 46.02 | 52.58 | 61.49 | `RESULT_burst.md` |
| Windows host, first run, at 20 Hz | 45.47 | 53.99 | 47.71 | `RESULT_paced.md` |

What the host rows mean: steps where the model does not run also took about 44-46 ms from Windows, and turning off
the Nagle delay did not change it, so about 43 ms per request is Docker Desktop's port forwarding on Windows, not the
monitor. That is a deployment caveat, not an E14 failure: a robot controller on the same Windows machine that calls
the container through localhost would use almost a whole 50 ms step (20 Hz) on transport. Run the caller in the same
container network, in WSL, or on Linux, where this forwarding cost does not apply (Abdallah's closed loop measured a
7.4 ms median API time from WSL).

The one-off model load on the first prediction is excluded (warm-up attempt). Inside the container the image has no
matplotlib, so that run has a table and CSV but no histogram.
