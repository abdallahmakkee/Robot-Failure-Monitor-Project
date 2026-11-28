# Docker check: real-arm POST /predict inside the container (item 09)

Run by Christia on 2026-11-28, Windows 11, Docker Desktop, image `robot-monitor` built from commit 2b65003
(final freeze: real arm M3_gbt_grip, sha256 3d58584b...). Command: `python scripts/docker_predict_check.py`.

Why: GET /health alone does not load the model (Abdallah's review). A prediction loads configs/frozen_model.json,
checks the model file's SHA-256 and runs the feature code, so it shows the container serves the frozen model.
5 development attempts (never the lockbox), first 5 s = 100 steps each, sent as joint_pos0..5 + joint_cmd0..5.

```
episode 1537: container risk 0.319169 alarm False probability 0.401 | local risk 0.319169 -> same
episode 1279: container risk 0.721506 alarm True probability 0.950 | local risk 0.721506 -> same
episode 647: container risk 0.520332 alarm False probability 0.776 | local risk 0.520332 -> same
episode 710: container risk 0.681112 alarm True probability 0.929 | local risk 0.681112 -> same
episode 2104: container risk 0.734479 alarm True probability 0.956 | local risk 0.734479 -> same

/health after the predictions: model M3_gbt_grip, frozen True, check_steps [100]
PASS: the container serves the frozen real-arm model
```

Result: the container's risk and alarm equal the frozen model run directly on the same attempts (to 1e-9), and the
API reports the frozen M3_gbt_grip with its single check at 5 s. Build time 505 s (most of it pip installing the
pinned packages). To rerun after a new freeze: rebuild the image, then the same command.
