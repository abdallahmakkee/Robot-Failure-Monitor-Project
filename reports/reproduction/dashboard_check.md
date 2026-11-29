# Dashboard check on the clean copy (task 05 / Nov 30 sign-off)

Run by Christia on 2026-11-29, Windows 11 laptop, fresh clone `rfm-clean` updated to main after the final freeze
(PR #20) and Rasha's dashboard (task 07). API started with `uvicorn serving.api:app --port 8000`, dashboard with
`streamlit run dashboard/app.py`. Camera videos not downloaded (2.9 GB), so "Only attempts with downloaded videos"
was unticked and the clips show "no video for this attempt".

| Check | Result |
|---|---|
| Made-up example (no data, no API) | Page loads: title, two camera panels, Play/Restart, risk chart with the alarm-threshold ticks, "sensors behind the ML alarm" table (`dashboard_madeup.png`) |
| Real arm through the API | Episode 0 (diffusion, 25.5 s, development attempt): 160 steps sent at 20 Hz of robot time, median round trip 7.5 ms. The chart is labelled "ML risk from the API (M3_gbt_grip, the deployed model)" (`dashboard_realarm_api.png`) |
| Frozen model, not the placeholder | The ML checks table has one row, at 5 s only: risk 0.757 against threshold 0.598, alarm. That is the frozen M3_gbt_grip's single check and its fa10 threshold from `configs/frozen_model.json` (`dashboard_realarm_checks.png`) |
| Explanation | "Sensors behind the ML alarm" lists the top SHAP contributions at the 5 s alarm (gripper tracking error first, +0.158 log-odds) |
| Rule alongside | R1 shown at 2, 4, 5, 6 and 8 s with its per-check threshold; it alarms at 5, 6 and 8 s on this attempt |
| Honesty note on the page | The page says this is a development attempt the deployed model was trained on, so its risk is optimistic, and points to the held-out scores |

Result: the dashboard runs on a clean copy and serves the frozen real-arm model through the API. Not checked here: the
videos (not downloaded) and the "held-out evaluation scores" view. Videos: see below.

## Videos (Nov 29, Christia's main working copy)

All videos downloaded with `python scripts/download_data.py --videos` ("All files present with the expected sizes"; two
dropped connections resumed from the partial files). Same API and dashboard commands as above, "Only attempts with
downloaded videos" ticked.

| Check | Result |
|---|---|
| Video clips | First failed with `FileNotFoundError` from `dashboard/data.py` `clip()`: the environment had been installed before `imageio-ffmpeg==0.6.0` was added to `requirements.txt`, so there was no ffmpeg. Fixed with `pip install imageio-ffmpeg==0.6.0`. After that both cameras play together, cut and cached on first view |
| Failure, episode 0 (diffusion, 25.5 s) | ML risk 0.757 at 5 s against 0.598: "ML alarm at 5 s: stop the robot". R1 also alarms at 5 s. Outcome revealed at the end: FAILURE, so both alarms were right (`dashboard_video_fail_ep0.png`, sensors `dashboard_video_fail_ep0_sensors.png`) |
| Success, episode 3 (diffusion, 12 s) | ML risk 0.396 at 5 s, below 0.598: no ML alarm. R1 below its threshold at every check: no rule alarm. Outcome: SUCCESS, so no false alarm (`dashboard_video_success_ep3.png`) |

Notes for Rasha (display only, nothing wrong with the numbers):
- The player has a fixed height (`components.html(..., height=620)` in `dashboard/app.py`), so on a wide screen the
  videos grow and the time labels under the chart are cut off. Zooming the browser out shows them; a larger height or
  `scrolling=True` would fix it.
- On an attempt with no alarm (episode 3) the "Sensors behind the ML alarm" table is still shown, with the features that
  raised the risk most at 5 s. A heading such as "Sensors that raised the risk most at 5 s (no alarm)" would avoid
  suggesting there was an alarm.

Result: the dashboard plays the real-arm videos with the frozen model's risk and alarm, and gets both checked attempts
right. Anyone whose environment predates `imageio-ffmpeg` in `requirements.txt` needs `pip install -r requirements.txt`
(on Python 3.13, every line except torch).
