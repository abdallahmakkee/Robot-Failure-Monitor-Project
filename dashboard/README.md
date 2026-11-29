# Dashboard (task 07)

The screen we demo: a real robot video with the risk going up and the alarm firing.

- **Code:** [`app.py`](app.py) (the page) and [`data.py`](data.py) (data, API calls, explanations, clips).
- **Tests:** [`tests/test_dashboard.py`](../tests/test_dashboard.py).

## Run it

Use the project environment, from the project folder.

```bash
uvicorn serving.api:app --port 8000           # terminal 1: the API (or the Docker image, same port)
streamlit run dashboard/app.py                # terminal 2: the dashboard (opens in the browser)
```

**Final model.** The API serves the frozen real-arm model (`configs/frozen_model.json`: M3_gbt_grip, refused if its
SHA-256 does not match), so nothing has to be built first. It checks each attempt once, at 5 s, so the API view shows
one risk point. (Before a freeze, run `python serving/monitor.py` once; that placeholder checks at 2, 4, 5, 6 and 8 s.)

**Demo check (2 minutes, Nov 30 sign-off).**

1. Sidebar: "Real arm (SO-101)", outcome "all", attempt **episode 0** (a failure). Press Play: at 5 s the ML alarm
   fires (risk 0.757, threshold 0.598); the true outcome, FAILURE, appears only at the end.
2. Attempt **episode 3** (a success): risk 0.396 at 5 s, no alarm, true outcome SUCCESS at the end.
3. Switch "ML risk from" to the held-out scores: episode 0's alarm is then at 6 s, and the sensors panel says it
   explains the deployed model at its own 5 s check.

Videos for these two: copy a teammate's `episode_0_*.mp4` and `episode_3_*.mp4` (0.6 MB in total) into
`dashboard/clips/`, or download the dataset videos below. They are git-ignored.

**Videos.** The camera videos come from the dataset: 25 files, 2.9 GB. Get them with:

```bash
python scripts/download_data.py --videos
```

With only some files downloaded, the page lists only the attempts whose top and front videos (or ready clips) are
both present.
Untick "Only attempts with downloaded videos" to see the others, which show the chart only. The first time an
attempt is opened, its clip is cut from the dataset's AV1 video and re-encoded to H.264, so any browser plays it.
That takes a few seconds, and the clip is cached in `dashboard/clips/` (git-ignored).

**Made-up example.** Choose "Made-up example" in the sidebar: it needs no data and no API. This is the skeleton
version, useful for checking the page on a clean machine.

## What the page shows (real arm, SO-101)

| Part | What it is |
|---|---|
| Top and front video | The attempt's two cameras, played together by one Play button. |
| ML risk | The model's failure risk at each check: 5 s for the frozen model (API); 2, 4, 5, 6 and 8 s, the times the evaluation uses, for the held-out scores. The dashed tick at each check is that check's alarm threshold (10% false alarms, the real arm's operating point). Each point appears as the video reaches its time. |
| Rule alarms | The best rule, R1 (the gripper closed fully shut, threshold per task), at the same checks. A filled marker means the rule alarmed. Its raw score is not plotted, because its direction is learned separately for each fold, so scores are not comparable across checks. |
| Alarm banners | "ML alarm at X s: stop the robot" and "Rule alarm at X s" appear at the alarm moment. |
| True outcome | Shown only when the video ends, so the audience guesses first. |
| Sensors behind the alarm | The five features that raised the deployed model's risk most at its alarm check (or at its last check if it never alarmed), in plain words. The frozen model has one check (5 s), so a held-out alarm at another time is explained at 5 s and the page says so. They come from the model's own SHAP values, the same method as task 07's SHAP tables; a test checks they add up to the model's risk. |
| All checks | Every check's numbers, for questions. |

## Where the ML risk comes from (sidebar switch)

**The API (deployed model), the default.**
- The page sends the attempt's readings to the API one step at a time, 20 steps per second of robot time, through
  `POST /session` and `POST /session/{id}/step`, exactly as a robot would. It shows the risk and alarm the API
  returns: the frozen M3_gbt_grip (`serving/monitor.py`), with its calibrated probability (under "All checks", so it does not give the outcome away).
- The page also shows the number of steps sent and the median round trip.
- **Caveat until Dec 1:** the listed attempts are development attempts, and the deployed model was trained on all
  development data. Its risk on them is therefore optimistic, and the page says so. After the lockbox opens, the
  demo attempts can come from the held-out policies, which the model has never seen.

**Held-out evaluation scores.**
- These are the same model's scores from the evaluation (`reports/task07/grip/armnetbench_M3_gbt_grip.csv`), where
  the attempt's policy was left out of training (unseen-policy folds), with that fold's threshold. They are what
  the reported results count.

**The rule's alarms always come from the held-out evaluation file** (`reports/predictions/armnetbench_R1.csv`).

## Not in it yet

- **Demo attempts.** Abdallah's task 08 picks 14 demo attempts (one success and one failure per policy). The page
  lists whatever attempts have downloaded videos, so his choice needs no code change. For a fixed demo list, add a
  filter on his list.
- **The simulator.** The page shows the real arm only, as the task asks. Simulator replays with the alarm on top are
  a possible addition for task 08 (`sim/render_label_clips.py` shows how to render them).
