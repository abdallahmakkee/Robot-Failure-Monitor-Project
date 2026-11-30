# Clean-machine reproduction check

Machine: LAPTOP-9P8II0Q7, Windows 11, Python 3.13.7
Date: 2026-11-29 21:07. Total time: 8.4 min.
Result: **7 of 9 steps passed.**

| Step | Result | Time (s) |
|---|---|---|
| Python version | PASS | 0.0 |
| Pinned package versions | FAIL | 0.0 |
| Raw data present | PASS | 0.0 |
| Task 01 cleaning reruns | PASS | 34.8 |
| Cleaned lists identical to the repo | PASS | 0.0 |
| Unit tests (pytest) | PASS | 54.1 |
| Task 02 smoke test | PASS | 358.6 |
| Task 03 smoke test | PASS | 57.7 |
| Docker installed | FAIL | 0.0 |

## What broke (send to Abdallah)

### Pinned package versions

```
torch: 2.6.0 installed, requirements.txt pins 2.5.1
```

### Docker installed

```
docker not found on PATH (install Docker Desktop; needed for the API)
```

## Notes on the two FAILs (added by hand, Nov 30)

- **Pinned package versions:** the clean copy was taken from main before PR 30. torch 2.5.1 has no Python 3.13
  build; current main's requirements.txt pins torch 2.6.0 for Python >= 3.13, so this step passes on current main.
- **Docker installed:** Docker is not installed on this laptop. The Docker check is covered by Christia's
  end-to-end run in Docker (12/12 pass, PR #35).
- The unit tests passed with the test fix that is now on main through PR 30.
- The data download dropped several times on a slow connection; rerunning `download_data.py` resumed it each time.
