# End-to-end API check (Checklist item 12)

Run 2026-11-29 15:39 against `http://127.0.0.1:8000` from Windows 11, Python 3.13.12.

**This run (Christia): the API in Docker.** Image built from main at 3cb73e2 (`docker build -t robot-failure-monitor .`), started with `docker run --rm -p 8000:8000 robot-failure-monitor`; the check ran on the Windows host, so every call goes through Docker Desktop's port mapping. That is why the round trip (6.6 ms median) is higher than Abdallah's local run (3 ms, `e2e_api_check.md`); the answers are identical to the frozen model to 1e-9. Script: `scripts/e2e_api_check.py`. Development attempts only; the lockbox is not read.

The frozen model was trained on these development attempts, so its alarms here say nothing about accuracy (held-out results: README and the lockbox). This check is about the API: it must give exactly the frozen model's answer.

**Overall: PASS** (12 of 12 checks)

| Check | Result | Detail |
|---|---|---|
| API starts and answers /health | PASS | HTTP 200, status ok |
| Real arm serves the frozen model | PASS | model M3_gbt_grip, frozen True, check steps [100] |
| 10 attempts streamed step by step: API = frozen model | PASS | 10 of 10 match (risk to 1e-9, same alarm, threshold 0.5980) |
| Whole-prefix /predict gives the same answers | PASS | 10 of 10 |
| Invalid request refused: unknown session | PASS | HTTP 404 (expected 404) |
| Invalid request refused: wrong number of readings | PASS | HTTP 422 (expected 422) |
| Invalid request refused: text instead of numbers | PASS | HTTP 422 (expected 422) |
| Invalid request refused: unknown dataset | PASS | HTTP 422 (expected 422) |
| Invalid request refused: empty body | PASS | HTTP 422 (expected 422) |
| Too-short attempt gives no check and says why | PASS | no check yet: the first one needs 100 steps |
| Server still healthy after bad requests | PASS | /health 200 |
| Per-step round trip fits a 20 Hz loop (50 ms) | PASS | median 6.6 ms, 99th percentile 30.3 ms, max 94.1 ms, 1000 calls |

## The 10 attempts (5 s check)

| episode | outcome | api_risk | frozen_model_risk | api_alarm | expected_alarm | probability | match |
|---|---|---|---|---|---|---|---|
| 385 | failed | 0.672871 | 0.672871 | True | True | 0.924 | True |
| 504 | succeeded | 0.320922 | 0.320922 | False | False | 0.405 | True |
| 672 | failed | 0.514881 | 0.514881 | False | False | 0.768 | True |
| 706 | failed | 0.606445 | 0.606445 | True | True | 0.873 | True |
| 890 | succeeded | 0.287224 | 0.287224 | False | False | 0.333 | True |
| 1033 | failed | 0.682571 | 0.682571 | True | True | 0.93 | True |
| 1250 | failed | 0.657973 | 0.657973 | True | True | 0.914 | True |
| 1504 | succeeded | 0.448195 | 0.448195 | False | False | 0.663 | True |
| 1818 | succeeded | 0.21189 | 0.21189 | False | False | 0.184 | True |
| 2431 | succeeded | 0.234345 | 0.234345 | False | False | 0.226 | True |
