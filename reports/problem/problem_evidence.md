# Task 01 (Rasha): problem evidence, cost weights and deployment bar

Fixed on 24 Nov 2026, before any model or rule is scored. The numbers used by the code are in
[`configs/costs_and_bar.json`](../../configs/costs_and_bar.json) and scored by
[`evaluation/costs.py`](../../evaluation/costs.py) (tested in `tests/test_costs.py`). The figures from our own
data are rebuilt by `python scripts/problem_numbers.py`.

**In one paragraph.** A missed grasp failure costs a pick-and-place cell about 10 times what a false alarm costs.
That is the time an operator spends noticing and clearing a stopped cell, compared with an abort and retry.
Good research grasping systems still fail 4–5% of picks, and policies like ours fail 54–86% of attempts on a real
arm. The monitor is **worth deploying if, in a 300-attempts-per-hour cell with 5% failures, it prevents at least
12 resets per 8-hour shift with at most 6 false alarms per hour**. In detection terms: it must catch at least
10% of failures in time while raising false alarms on no more than 2.1% of successful attempts.

## 1. How often grasps fail

| Setting | Failure rate | Source |
|---|---|---|
| Dex-Net 4.0, two-gripper robot, bins of up to 25 novel objects | under 5% (reliability "greater than 95%", more than 300 picks per hour) | [Mahler et al., *Science Robotics* 2019](https://goldberg.berkeley.edu/pubs/Ambidextrous-Grasping-Science-Robotics-Jan-2019.pdf), abstract |
| Same paper, best hand-coded baseline, harder (level 2) objects | 20% (reliability 80%; 93% on level 1) | same, Results |
| QT-Opt, real robots, previously unseen objects, 700 trial grasps | 4% (96% success) | [Kalashnikov et al., CoRL 2018](https://arxiv.org/abs/1806.10293); [Google Research blog](https://research.google/blog/scalable-deep-reinforcement-learning-for-robotic-manipulation/) |
| Google's earlier supervised grasping system, same test | 22% (78% success) | same blog |
| ArmNetBench, 3,118 policy rollouts on real SO-101 arms, 12 tasks | 73% | [Selvaraj, Uttini & Kuosmanen, arXiv 2611.03168, 2026](https://arxiv.org/abs/2611.03168) |
| **Our real-arm set** (ArmNetBench single-arm, 2,047 kept attempts, 7 policies) | **74.8%**; per policy 53.6% (pi0.5) to 85.9% (SmolVLA); per task 50% to 100% | our data, `in_data_figures.csv` |
| **Our simulator set** (RoboMimic Can MG, 3,900 attempts) | **81.6%**; 60.3% on the checkpoints used for within-policy tests | our data, `in_data_figures.csv` |

**What we take from it.** A well-tuned cell fails about 1 pick in 20 to 25. Harder objects or weaker
policies fail 1 in 5. Our data fails far more often because the policies are partly trained. So every cost and
precision number is reported after reweighting to **5%, 10% and 20% failures**, with 5% as the reference
(plan, section 7). Detection rate and false-alarm rate do not depend on the failure rate, so this reweighting is
exact for them.

## 2. What a failed grasp and a stopped cell cost

| Fact | Figure | Source |
|---|---|---|
| A small stop (misfeed, jam, blocked sensor) | "typically a minute or two", cleared by the operator, usually "well under five minutes" | [Vorne, *Six Big Losses* (oee.com)](https://www.oee.com/oee-six-big-losses/) |
| Real-arm failures with no monitor | ran a median **19.1 s** (middle half 16.7–27.2 s) after the 5 s prediction time until the operator stopped them, then the operator reset the scene by hand. Successes took a median 11.0 s in total | our data; protocol from [arXiv 2611.03168](https://arxiv.org/abs/2611.03168) ("There was no set time limit and the operator stopped each rollout") |
| Cost of an hour of unplanned downtime, whole plant | $36,000 (fast-moving consumer goods) to $2.3 million (large automotive plant); up to $150,000 for small and medium manufacturers | [Siemens/Senseye, *The True Cost of Downtime 2024*](https://assets.new.siemens.com/siemens/assets/api/uuid:1b43afb5-2d07-47f7-9eb7-893fe7d0bc59/TCOD-2024_original.pdf), pp. 2–3, 7 |
| How often large plants stop | 25 unplanned downtime incidents and 27 hours lost per facility per month | same, p. 3 |
| Total for the world's 500 biggest companies | about $1.4 trillion a year, 11% of revenue | same, p. 3 |
| Robot piece-picking rates in industry | 500 to 2,400 picks per hour, depending on items and system design | [Bond, *Modern Materials Handling*, Jul 2017](https://www.mmh.com/article/robotic_piece_picking_hits_tipping_point/other), quoting RightHand Robotics |

The dollar figures are for whole plants. A single cell costs that much only when it stops the line behind it.
So the cost model below is in **cell time**, which holds in every sector. Dollars follow by multiplying by the
plant's own hourly cost.

## 3. Cost weights: missed failure 10, false alarm 1, tracking request 0.2

Each weight is the extra cost of that event compared with the correct decision. A caught failure and a correct
pass cost 0. The unit is one false alarm.

| Event | What happens in the cell | Time cost | Weight |
|---|---|---|---|
| False alarm | An attempt that would have succeeded is aborted at about 5 s, the arm returns home and starts again. About one success cycle is lost | ≈ 11 s (median real-arm success length) | **1** |
| Missed failure | The doomed attempt keeps running until someone notices, then the operator clears and resets the cell | ≈ 19 s of watching + ≈ 90 s reset (middle of Vorne's "a minute or two") ≈ 109 s | **10** (109 / 11 = 9.9) |
| Tracking request | Camera-based object tracking runs for that attempt: vision compute, latency and camera wear. No cell time is lost | team choice: 5 requests cost as much as one needless abort | **0.2** |

- **Score.** Cost per attempt = 10 × (failure rate) × (1 − detection rate) + 1 × (1 − failure rate) ×
  (false-alarm rate) + 0.2 × (share of attempts that request tracking). It is reported as the saving against no
  monitor (cost 10 × failure rate), at 5%, 10% and 20% failures.
- **What it implies.** For a calibrated risk, an alarm lowers expected cost once the risk is above
  1 / (1 + 10) = **9.1%**. This is a check on calibrated models, not a threshold rule. Thresholds are still set on
  validation folds at the fixed false-alarm rates.
- **Sensitivity, fixed now.** Every cost result is also shown for a missed-failure weight of 3, 5, 10, 20 and 50,
  and a tracking weight of 0.05, 0.1, 0.2, 0.5 and 1.0. A conclusion is called robust only if it holds for every
  missed-failure weight from 5 to 20 at tracking 0.2. Cheaper resets (automatic re-feeding) pull the ratio
  towards 5. Line-stopping cells push it towards 20 and beyond.

## 4. Deployment bar: at least 12 resets prevented per shift, at most 6 false alarms per hour

**Reference cell:** 300 attempts per hour (the Dex-Net 4.0 rate, below the 500–2,400 industry range, so a
conservative count of attempts), 5% failures, an 8-hour shift. That is 2,400 attempts and 120 failures per shift.

- **Y = 6 false alarms per hour.** EEMUA 191, the alarm-system guide used in process industries, rates fewer than
  1 alarm per 10 minutes as "very likely to be acceptable". It rates 1–2 per 10 minutes as "manageable" and more
  than 10 as "very likely to be unacceptable" ([Reising & Montgomery, Honeywell/ASM Consortium, CCPS 2005](https://process.honeywell.com/content/dam/process/en/documents/document-lists/doc_asm-consortium/white-papers/February%2028%202005%20-%20Acheiving%20Effective%20Alarm%20System%20Performance%20Benchmarking.pdf),
  Table 1). Up to 12 per hour is "the maximum manageable for an operator", and above it alarms get missed or
  ignored ([VanCamp, *Chemical Engineering*, 2016](https://www.chemengonline.com/alarm-management-numbers/)).
  We take the "very likely acceptable" edge: 6 per hour. In cell time, 6 false alarms cost 66 s per hour (1.8%
  of throughput).
- **X = 12 resets prevented per shift.** That is 10% of the 120 failures, or 1.5 per hour. At the bar the
  monitor saves 12 × 109 s ≈ 21.8 minutes per shift and loses 48 × 11 s ≈ 8.8 minutes to false alarms. The net
  gain is 13 minutes per shift, 2.5 times what its false alarms cost. Break-even would be about 5 resets, so 12
  leaves a clear margin.
- **"Prevented" means caught in time.** A caught failure counts only if its alarm came at least one abort time
  before the failure. Abort time is measured in the stop-and-retry test (Task 05). Lead time against abort time is
  measured in experiment E16. Until both are measured, every caught failure counts. That favours the monitor and
  is labelled as such.

**The bar as an operating point** (`bar_by_cell.csv`, figure `deployment_bar.png`): at the reference cell the
monitor must reach a **false-alarm rate ≤ 2.1%** (6 / (300 × 0.95)) **and detection ≥ 10%** (12 / 120).

| Attempts per hour | 5% failures | 10% failures | 20% failures |
|---|---|---|---|
| 150 | FA ≤ 4.2%, caught ≥ 20% | FA ≤ 4.4%, caught ≥ 10% | FA ≤ 5.0%, caught ≥ 5% |
| **300 (reference)** | **FA ≤ 2.1%, caught ≥ 10%** | FA ≤ 2.2%, caught ≥ 5% | FA ≤ 2.5%, caught ≥ 2.5% |
| 600 | FA ≤ 1.1%, caught ≥ 5% | FA ≤ 1.1%, caught ≥ 2.5% | FA ≤ 1.3%, caught ≥ 1.3% |

**Verdict rule, fixed now** (`deployment_verdict`, `bootstrap_bar`):

- **Clear pass:** the lower 95% bound of resets prevented is ≥ 12 *and* the upper bound of false alarms per hour
  is ≤ 6.
- **Pass, not conclusive:** both point estimates meet the bar, but an interval crosses it.
- **Fail:** either point estimate misses.
- Intervals use 1,000 bootstrap resamples of attempts, seed 490.
- The verdict is decided on the recommended monitor's **lockbox** predictions. Pooled leave-one-policy-out
  predictions are reported beside it as supporting evidence.

**The bar is stricter than the plan's primary comparison, on purpose.** The primary comparison (ML against the
best rule at 10% false alarms) answers the science question: is ML better? The bar answers the deployment
question: is it good enough? At 10% false alarms the reference cell would see 28.5 false alarms per hour. That
is well above what an operator accepts.

The plan's preliminary real-arm result shows this. ML caught 61% of failures at 17.5% false alarms (5 s), which
would mean about 50 false alarms per hour: a **fail** on Y even though it beats the rule. So experiments E1 and
E2 also report detection at the bar's 2.1% false-alarm rate. The lockbox holds only about 100–200 successful
attempts, so 2.1% rests on 2–4 false alarms. A "pass, not conclusive" verdict is therefore the likely best case,
and we will say so rather than round it up.

## 5. Requirements from users: defaults and how to refine them

| Requirement (plan, section 1) | Default fixed now | Refined by |
|---|---|---|
| False alarms per hour an operator tolerates | 6 (EEMUA "very likely acceptable") | Interview with an integrator or operator, if arranged before the Nov 25 sign-off |
| How early a warning must come | At least one measured abort time before the failure | Task 05 measures abort time; E16 compares it with lead time |
| What a reset costs | 90 s of cell time; weight 10 against a false alarm | Interview; the sensitivity grid covers 3–50 |

If the interview happens, its answers go in this table with the date. The config changes only with all three
signatures before anyone trains. After the sign-off the bar does not move.

## 6. Notes for the team, found while computing these numbers

- **Checkpoint numbering.** The plan's preliminary table uses checkpoints 10–13 (1-based). The cleaned file
  `robomimic_attempts_clean.csv` numbers them 0–12, so plan checkpoint 10 (43%) is `checkpoint == 9` (43.3%)
  and plan 13 (68%) is `checkpoint == 12` (67.7%). Please use the 0-based numbers from the file in all code.
- **A task with no successes.** "Push the Displayport cable into the cable holder" failed on all 270 kept
  attempts. Per-task rules and per-task false-alarm rates are undefined there. Leave its attempts in the detection
  rate, but out of any per-task false-alarm figure.
- **Length leaks the outcome.** Every real-arm failure but one was still running at 5 s, and only 1 success had
  ended (0.2%). The rule of dropping attempts that already ended removes almost nothing at 5 s.

## Sources (all opened and checked on 24 Nov 2026)

- Mahler, Matl, Satish, Danielczuk, DeRose, McKinley, Goldberg. *Learning ambidextrous robot grasping policies* (Dex-Net 4.0). Science Robotics, 2019. [PDF](https://goldberg.berkeley.edu/pubs/Ambidextrous-Grasping-Science-Robotics-Jan-2019.pdf)
- Kalashnikov et al. *QT-Opt: Scalable deep reinforcement learning for vision-based robotic manipulation.* CoRL 2018. [arXiv 1806.10293](https://arxiv.org/abs/1806.10293); Irpan & Pastor, [Google Research blog](https://research.google/blog/scalable-deep-reinforcement-learning-for-robotic-manipulation/), Jun 2018
- Selvaraj, Uttini, Kuosmanen. *Rollout then Recycle: 3,718 labelled real-robot episodes from benchmarking 7 policies on 12 tasks.* arXiv 2611.03168, Nov 2026. [arXiv](https://arxiv.org/abs/2611.03168)
- Siemens / Senseye. *The True Cost of Downtime 2024.* [PDF](https://assets.new.siemens.com/siemens/assets/api/uuid:1b43afb5-2d07-47f7-9eb7-893fe7d0bc59/TCOD-2024_original.pdf)
- Vorne Industries. *Six Big Losses in Manufacturing.* [oee.com](https://www.oee.com/oee-six-big-losses/)
- Reising & Montgomery. *Achieving effective alarm system performance: results of ASM Consortium benchmarking against the EEMUA guide for alarm systems.* 20th CCPS International Conference, 2005. [PDF](https://process.honeywell.com/content/dam/process/en/documents/document-lists/doc_asm-consortium/white-papers/February%2028%202005%20-%20Acheiving%20Effective%20Alarm%20System%20Performance%20Benchmarking.pdf)
- VanCamp. *Alarm management by the numbers.* Chemical Engineering, Mar 2016. [chemengonline.com](https://www.chemengonline.com/alarm-management-numbers/)
- Bond. *Robotic piece picking hits tipping point.* Modern Materials Handling, Jul 2017. [mmh.com](https://www.mmh.com/article/robotic_piece_picking_hits_tipping_point/other)
