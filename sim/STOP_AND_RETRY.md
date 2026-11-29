# Stop-and-retry loop (task 05): how to run it

The simulator calls the failure-monitor API at every step (20 Hz). On an alarm the robot stops, returns home and
retries, at most 2 times. The run compares four setups on the same seeds:

| Setup | Monitor | Served by |
|---|---|---|
| `none` | no monitor | — |
| `timeout` | R0: stop at the step 95% of development successes are done by | the loop itself |
| `rule_R11` | best simulator cheap rule, frozen on development data | the API |
| `M2_rf_full` | the memo's frozen full-sensor model (`models/final_robomimic_full.joblib`, M2_rf): the 26 cheap readings plus the can's position | the API |

Nothing is trained or tuned on the new attempts (E3 second and third dated notes). Both monitors are refused if they
are not the frozen ones: M2_rf by its SHA-256, R11 by its setting, direction and threshold.

## Step 0: freeze the disturbances (Checklist task 06, before any monitor runs)

The plan wants the policy to fail in about 10–20% of attempts with no monitor, under disturbances that are frozen
and committed **before** any monitor is tested. The hooks are in the loop and read
[`configs/disturbances.json`](../configs/disturbances.json):

| Setting | What it does |
|---|---|
| `start_range_scale` | widens the can's start positions |
| `action_noise_std` | adds noise to the arm commands |
| `can_friction_scale` | makes the can more slippery |
| `push` | gives the can a small push |

- **The file ships with no disturbance.** Abdallah's re-fit run found our policy already fails in 11–14% of
  attempts, which is inside the target. So "no disturbance" may already be the right frozen choice. That is the
  team's call (task 06).
- **To tune:** run only the `none` setup, which uses no monitor. For example:
  `python sim/stop_and_retry.py --policy "$CK" --setups none --attempts 100 --seed 9000 --tag tune1`
  Use seeds 9000+, which are never used for the comparison.
- **To freeze:** set `"frozen": true`, then commit the file. Mention the commit to Christia and Rasha.
- **Every run records the settings and their SHA-256** in `run_info_<tag>.json`. The summary says whether they were
  frozen.

- Code:
    - [`sim/stop_and_retry.py`](stop_and_retry.py): the loop, the disturbances and the real-time option.
    - [`serving/loop_monitors.py`](../serving/loop_monitors.py): the two frozen monitors.
    - [`sim/stop_and_retry_summary.py`](stop_and_retry_summary.py): tables and the time-breakdown plot.
    - [`sim/offline_estimate.py`](offline_estimate.py): the fallback.
- Tests: [`tests/test_stop_and_retry.py`](../tests/test_stop_and_retry.py), on a fake simulator through the real API.

## Run it (WSL/Linux, the machine with the trained policy)

Two terminals, both in the project folder.

**Terminal 1: the API (project environment).**

```bash
source .venv/bin/activate
python serving/monitor.py           # once: the API's default model (if serving/artifacts/ is empty)
python serving/loop_monitors.py     # once: rule R11 -> serving/artifacts/; also checks the frozen M2_rf file
uvicorn serving.api:app --port 8000
```

**R11 is the frozen rule.** The selection memo deploys R11 for the simulator's cheap sensors (R5), so
`scripts/select_and_freeze.py --freeze` records its setting, direction and 5% threshold through `freeze_rule` in
`serving/loop_monitors.py` (chosen on all development data, nothing from new simulator data). After that freeze,
`python serving/loop_monitors.py` refuses to build an R11 that differs from `configs/frozen_model.json`.

**Terminal 2: the loop (simulator environment `sim-env`).**

```bash
source ~/sim-env/bin/activate
export PYTHONPATH= MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
CK=experiments/results/bc_rnn_can_ph/bc_rnn_can_ph/20261125092839/models/model_epoch_350_low_dim_v15_success_0.68.pth

# 1. pipeline check (tuning seeds 9000+ only, never 3000-3202; about a minute): it must print picks and an API latency
python sim/stop_and_retry.py --policy "$CK" --attempts 2 --seed 9000 --tag check

# 2. the run: 200 fresh attempts x 4 setups, seeds 3003-3202 (only after the final freeze and the memo is signed;
#    3000-3002 were used in pipeline checks: E3 fourth dated note)
python sim/stop_and_retry.py --policy "$CK" --attempts 200 --seed 3003 --tag s3003_n200
```

For more speed, run several seed ranges in parallel, each with its own tag. For example, 4 runs of 50 attempts
(`--attempts 50`) with `--seed 3003`, `3053`, `3103` and `3153`. One API serves them all. Then give the summary all the
tags: `python sim/stop_and_retry_summary.py --tag a b c d --out s3003_n200`. It refuses parts that overlap, leave a gap
or used different settings.

**To show the API really answers 20 times per second**, add `--realtime` to a short run. Without it the simulator
runs as fast as it can, but it still asks the API at every step. For example:
`python sim/stop_and_retry.py --policy "$CK" --attempts 3 --seed 9000 --realtime --tag realtime`
It records the API's round-trip time per call.

**Then the summary (project environment):**

```bash
python sim/stop_and_retry_summary.py --tag s3003_n200
```

This writes `reports/closed_loop/stop_and_retry_s3003_n200.md` and `.csv`. Raw rows are in
`experiments/results/stop_and_retry/`, which is git-ignored.

## What it measures

- **Successful picks per hour** per setup, with a bootstrap 95% interval over attempts. Also paired differences on
  the same seeds: each monitor vs no monitor, model vs rule, and each vs the timeout.
- **Stop time, measured in the simulator** (not assumed).
    - Steps from the alarm until the arm is still (end-effector below 1 cm/s, hold command).
    - Then steps until it is back at its start pose (within 1 cm and 0.1 rad, gripper open). The return is a
      joint-space move at up to 1 rad/s per joint, as an industrial arm does after an abort (`go_home`). Driving the
      gripper straight home with the policy's pose controller left the arm stuck at the elbow's joint limit in 3–4
      of 18 test stops; the joint move reached home in all 18.

**Pipeline check, Nov 28 (seeds 9000–9003, tuning seeds, compared with nothing).** Our policy (epoch 350) through
the API, 4 attempts × 4 setups:
- 7 stops, all reached home, none hit a cap. Stop time (hold + return): median 2.1 s, longest 3.05 s; the hold
  alone took 0.2–0.45 s.
- API round trip per step: median 4.4 ms, 99th percentile 17.9 ms (20 Hz leaves 50 ms).
- Same seeds give the same run: every setup without an alarm matched "no monitor" step for step. This needed one
  fix: reading the sensors with `force_update=True` re-sampled them and changed the policy's next observation.
    - Reported in simulated seconds: median, 95th percentile and maximum, plus how often a cap was hit (2 s hold,
      10 s return).
- **API round trip per step** (wall clock). 20 Hz leaves 50 ms per step.
- **Counts:**
    - stops, and retries that ended in a pick;
    - manual resets (any attempt that ends without a pick);
    - a person called after the third stop;
    - caught failures vs needless stops, judged by the unmonitored run on the same seed.

**Pipeline check, Nov 29, after the reset fix (seeds 9000-9019, setups none, timeout, R11; compares nothing).** 16 of 20
picks with no monitor. 13 stops on 5 seeds, all timeout stops: median 2.9 s (hold + return), 1.4 to 3.85 s, no caps; API
4.7 ms median, 23.1 ms at the 99th percentile. This replaces the Nov 28 stop time (2.1 s), measured before the fix.

**Task 08 run, Nov 29 (seeds 3003-3202, all four setups): the final stop time.** 81 stops, all timeout stops at step 131:
median 1.9 s, 95th percentile 3.35 s, longest 3.75 s, no caps. It replaces both values above
(`reports/closed_loop/stop_and_retry_s3003_n200.md`). Neither monitor alarmed, so a stop at step 45 was not measured.

## Rules of the run

- **One attempt = one pick.** The scene comes from the seed. Every setup gets the same seeds, so the comparison is
  paired.
- **A try that is not stopped** runs until success or the 400-step horizon (the same horizon as the recordings).
- **On an alarm:** stop, return home, then retry from the scene as it is now. The can is not put back. The policy's
  memory and the API session start fresh. A third alarm stops the robot and calls a person.
- **Time:** every simulator step is 1/20 s. An attempt that ends without a pick adds `reset_seconds` from
  `configs/costs_and_bar.json`.
- **Check time:** the frozen monitors exist at step 45 (2.25 s) only, so that is the one check.
- **Rule of the plan:** whichever setup gives the most picks per hour is stated first. Abdallah's re-fit extra
  found that a timeout wins in this cell.

## Go / no-go (Nov 28)

The loop counts as **working** when the pipeline check prints picks for every setup and the summary shows:

- a measured stop time with no caps hit;
- an API median round trip well under 50 ms.

If it does not work by Nov 28, the plan says to switch to the offline estimate and say so. That fallback is ready:
[`sim/offline_estimate.py`](offline_estimate.py) uses the same frozen monitors and timeout on our policy's
recorded attempts. It runs in the project environment, with no simulator needed:

```bash
python sim/offline_estimate.py --recordings "experiments/results/closed_loop/test_s*.hdf5" --stop-seconds 2 --tag ours
```

How it works:

- Time saved = the time left after the alarm. Retries are assumed to succeed at the policy's base rate (the
  plan's definition).
- Every output is titled "ESTIMATE".
- If the live loop ran, pass its measured median stop time as `--stop-seconds`. The table is also given for 0, 2
  and 5 s.
- The recordings are the 500 test attempts Abdallah already made (seeds 2000–2499). They are test data only.
