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

Result: the dashboard runs on a clean copy and serves the frozen real-arm model through the API. Not checked: the
videos (not downloaded) and the "held-out evaluation scores" view.
