# Analysis plan: one entry per experiment, written before it runs

Fixed on 24 Nov 2026 (Task 01, Rasha), before any model or rule is scored. Each entry gives the question, the
plot or table that answers it, and what each outcome means. Results that are not listed here as **primary** are
labelled **secondary** in the report.

To change an entry, add a dated note under it saying what changed and why. Never edit it silently, and never
change it after that experiment has produced numbers. Cost weights and the deployment bar are in
[`configs/costs_and_bar.json`](../configs/costs_and_bar.json), with reasons in
[`reports/problem/problem_evidence.md`](../reports/problem/problem_evidence.md).

## Shared definitions (apply to every entry)

- **Failure = positive class.** *Detection* = share of failures with an alarm by the prediction time.
  *False-alarm rate* = share of successes with an alarm by that time.
- **Prediction times.** Can: steps 15, 30, 45, 60 (0.75, 1.5, 2.25, 3 s). Real arm: 2, 4, 5, 6, 8 s. Attempts that
  already ended are dropped at that time.
- **Threshold at a fixed false-alarm rate.** Chosen on validation folds only (nested CV), then applied unchanged
  to the test fold. Detection is never read off the test fold's own curve.
- **Best rule.** The rule with the highest validation-fold detection at the operating point, chosen per dataset
  and per prediction time on training data. The report always shows the best rule, never the average rule. On the
  real arm, rules get per-task thresholds.
- **"Beats" (fixed now).** A paired bootstrap 95% interval of the detection difference (same attempts, 1,000
  resamples by attempt) lies entirely above 0.
- **"Clearly beats"** = beats, and the point difference is at least 5 percentage points.
- **"Matches"** = the lower 95% bound of (candidate − reference) is no lower than −5 points.
- ROC-AUC differences are tested with DeLong; everything else uses the paired bootstrap.
- **Checkpoint numbers** are 0-based, as in `data/processed/robomimic_attempts_clean.csv`. The plan's table
  checkpoints 10–13 are 9–12 here.
- **Lockbox.** Opened once, on Dec 1, only for E1, E2, E17 and E18. No entry below is re-run on the lockbox
  after it is opened.
  - **Dated note, Nov 30 (Abdallah, agreed by Christia and Rasha), written before the lockbox is opened.** The
    lockbox run moves from Dec 1 to Nov 30, to leave all of Dec 1 for the write-up before the Dec 2 deadline. Nothing
    else changes: still opened once, only for E1, E2, E17 and E18, with the frozen models and thresholds of the signed
    memo, by `scripts/lockbox_run.py --open-lockbox` from a clean main, with the team together.

## Primary experiments

### E1. Real arm, unseen policies (primary comparison 1)
- **Question:** On the 2 lockbox policies, does the ML monitor (cheap sensors, no task input) catch more failures
  at 5 s with 10% false alarms than the best rule given the task?
- **Plot:** Detection vs false-alarm curves at 5 s, ML and best rule on one plot, with the 10% point marked and
  its bootstrap interval. Beside it, the paired difference with its 95% interval. Secondary panel: the same at
  2, 4, 6 and 8 s, and detection at the deployment bar's 2.1% false-alarm rate.
- **Outcomes:**
    - Interval above 0: ML beats rules on a real arm, the headline.
    - Interval includes 0: no evidence ML is better. Decision table row: "Deploy the best rule".
    - Interval below 0: the rule is better; say so first in the talk.

### E2. Simulation, unseen checkpoints (primary comparison 2)
- **Question:** On held-out Can checkpoints, does the adaptive monitor (A5) catch more failures by 2.25 s at 5%
  false alarms than the best non-ML baseline, rule-based escalation (R9) included?
- **Plot:** Detection vs false alarms at 2.25 s for A5, best rule, cheap-only and full-sensor models. Also a
  bar of the paired difference with its interval, and precision after reweighting to 5%, 10% and 20% failures.
- **Outcomes:**
    - Interval above 0: the adaptive monitor beats rules on unseen policies.
    - Includes 0: no gain over rules, so the decision table decides.
    - Below 0: rules win in simulation; report beside E1.

- **Dated note, Nov 28 (Abdallah, agreed by the team), written before the lockbox is opened.** The simulator lockbox
  holds two kinds of attempts (`data/splits/robomimic_splits.csv`, split "lockbox"): all 300 attempts of the unseen
  checkpoints 8 and 11, and 60 held-out attempts of each development checkpoint 7, 9, 10 and 12 (240 in all, never
  used for training, tuning or any look). E2 above is about the first kind and stays the headline, unchanged.
  The second kind is reported as a separate secondary panel, "same checkpoints, held-out attempts": every monitor
  E2 reports, with the same frozen models, thresholds, check time (2.25 s) and paired bootstrap comparison of ML
  vs the best rule, computed on those 240 attempts only. It is the project's only untouched same-policy test (the
  real-arm lockbox holds whole policies only), the counterpart of E4's within-policy result on development data.
  The two panels are never pooled into one number. Only the counts above were looked at to write this note (no
  outcome).

### E3. Closed loop in the simulator (primary comparison 3, if it runs; go/no-go Nov 28)
- **Question:** With frozen disturbances (10–20% failure), does our monitor give more successful picks per hour
  than no monitor, a timeout (R0) and the best rule? Four setups, same seeds, about 500 attempts each.
- **Plot:** Successful picks per hour per setup with 95% intervals. Stacked bars of where time went: successful
  cycles, failures needing a person, aborts that saved a pick, needless aborts.
- **Outcomes:**
    - Monitor above all three (intervals do not overlap the best rule): early warnings save real picks.
    - Offline gains but no gain here: do not deploy; say whether alarms came too late (see E16) or retries were
      no better.
    - Not running by Nov 28: replace it with the offline replay estimate, labelled "estimate" everywhere.

- **Dated note, Nov 27 (Abdallah), written before any closed-loop run. REPLACED as the main E3 by the second note below;** kept as written because the re-fit it describes was run (labelled extra, see below). What changed and why:
  - *Finding that forces it:* our BC-RNN policy (epoch 350) succeeds in 89 of 100 attempts (seed 490), but the
    simulator monitor trained on the RoboMimic checkpoints does not transfer to it: at 2.25 s it catches 0 of 11
    failures; at 3 s it catches 7 of 11 with 53% false alarms. Our policy is slower (first success at step 87,
    median 114, vs 44 and 75 in the dataset), so the dataset's thresholds do not fit. Rules tuned on the dataset
    face the same shift.
  - *Change:* every monitor in E3 (ML and rule) is re-fitted on our own policy's attempts before the loop.
    Data: 1,000 recorded attempts of the same policy, seeds 1000-1999 (4 runs of 250, seeds 1000, 1250, 1500,
    1750), never used for anything else. The 100 seed-490 attempts above are used only for this note.
  - *ML monitor:* GBT (M3, cheap sensors, task 07 settings) trained on those 1,000 attempts; threshold at 5%
    false alarms from 5-fold out-of-fold scores of the successes. *Rule:* R11 (best simulator cheap rule at
    2.25 s on development data), threshold re-set the same way on the same attempts.
  - *Check times:* 2.25 s stays primary (as fixed for the simulator); 3 s and 4 s are secondary, because our
    policy is slower. No other time is used.
  - *Loop:* fresh attempts with new seeds (2000 onward), the same seeds for all four setups (no monitor, timeout
    R0, R11, ML). On an alarm the attempt is aborted and the next attempt starts (new seed); a failure without an
    alarm runs to the 400-step horizon and costs a manual reset (reset_seconds in configs/costs_and_bar.json).
    Outcome = successful picks per hour with bootstrap 95% intervals, as in E3.

- **Second dated note, Nov 27 (Abdallah, agreed with Christia), replaces the note above as the main E3. Written
  before any run of the frozen monitors in the loop.**
  - *Why:* the note above re-fits the monitors on 1,000 newly generated simulator attempts. That breaks the
    project rule that new simulator data never trains or tunes anything (README, data section). The team had not
    agreed to it, and the re-fit loop was run anyway (results in `reports/closed_loop/`). It is kept only as a
    labelled extra, "added after the plan; run before the team agreed", reported next to the main E3, never
    instead of it.
  - *Main E3: frozen monitors only.* Nothing is trained, tuned or re-thresholded on new simulator data.
    - Headline: rule R11 (the selection memo's recommendation for the simulator with cheap sensors), with the
      setting, direction and 5% threshold at 2.25 s fixed on development data at signing.
    - Second row: the frozen M2_rf with full sensors (the memo's full-sensor choice, `models/final_robomimic_full.joblib`),
      its frozen 5% threshold at 2.25 s. The can's position comes from the recorded object observations.
    - Baselines: no monitor, and timeout R0 at a step fixed on development data: the 95th percentile of the
      first-success step of the development successes (checkpoints 7, 9, 10, 12, split "dev"). Not from our policy.
  - *Attempts:* the 500 fresh attempts already recorded (seeds 2000-2499, `sim/record_attempts.sh test`), used
    only as test data. The 1,000 attempts of seeds 1000-1999 are not used by the main E3.
  - *Check time:* 2.25 s only (the frozen models exist only at the headline time).
  - *Time accounting and outcome:* as in the note above (stop costs its time plus the arm returning home, a missed
    failure runs to the horizon plus a manual reset); successful picks per hour with paired bootstrap 95% intervals.
  - *Already seen before this note:* the task 05 placeholder (GBT, cheap, development data) on 100 attempts of
    seed 490: 0 of 11 failures caught at 2.25 s. No result of the frozen R11 or the frozen RF on our policy has
    been seen. The re-fit loop's numbers have been seen (they are the labelled extra).
  - *Reporting rule (both results):* each monitor's detection is given with its false-alarm rate; and whichever
    setup gets the most picks per hour is stated as plainly as the ML result. In particular, if a timeout beats
    the monitors, the summary says so first ("a timeout beats both here, because failures in this cell do no
    damage before it fires").
  - *When:* after the memo is signed and the models are frozen (Nov 29), before the lockbox opens.

- **Third dated note, Nov 28 (Abdallah, agreed with Christia and Rasha), refines the second note. Written before
  any comparison run of the live loop (only Rasha's pipeline checks on seeds below 3000, which compare nothing).**
  - *Attempts:* fresh seeds 3000-3199 (200 attempts per setup, the same seeds for every setup), not the 500
    recorded attempts of seeds 2000-2499: the no-monitor outcome of those has already been seen in the re-fit extra.
    Seeds 9000 and up are for tuning only and never compared.
  - *Loop:* Rasha's live stop-and-retry loop (`sim/stop_and_retry.py`, task 05), calling the API at every step. On
    an alarm the arm stops, returns home and retries, at most 2 retries; a third alarm counts as a manual reset.
    The stop and return time is measured in the simulator, not assumed.
  - *Setups:* none; timeout R0 at step 131 (95% of the development successes are done by then); R11 at step 45
    with its development setting and threshold (headline); the frozen M2_rf with full sensors at step 45 (second
    row; the can's position from the simulator's object observations). The frozen cheap logistic regression is
    not used: it is no longer the memo's cheap-sensor ML pick, and the memo deploys R11 there.
  - *Disturbances (task 06):* none. Our policy already fails in 11-14% of attempts, inside the plan's 10-20%;
    `configs/disturbances.json` is committed with no disturbance and `"frozen": true` before the comparison run.
  - *When:* after the final freeze (the API checks each model file's SHA-256), before the lockbox opens.
  - Everything else as in the second note: outcome, reporting rule (false alarms with every detection; the setup
    with the most picks per hour stated first and plainly).

- **Fourth dated note, Nov 29 (Rasha; agreed by Christia, Abdallah to confirm by approving the PR that adds this note),
  changes only the third note's seeds. Written before any comparison run.**
  - *Attempts:* seeds **3003-3202** (200 attempts per setup, the same seeds for every setup) instead of 3000-3199.
  - *Why:* seeds 3000-3002 are no longer fresh. `sim/STOP_AND_RETRY.md` gave seed 3000 as the pipeline-check example,
    so Abdallah's checks of Nov 28 ran all four setups on 3000-3001 (tag `check`) and 3000-3002 (tag `realtime`), with
    picks per hour (commit 09f1489, branch `abdallah/loop-reset-fix`, not on main). They used the cheap logistic
    regression, which is no longer a setup. They are dropped and not reported; that
    commit's before/after picks for the reset fix are on the tuning seeds 9000-9019.
  - *Correction to the third note:* it says the only earlier runs were "pipeline checks on seeds below 3000". Besides
    3000-3002 above, the pipeline checks Rasha reports are on 9000-9019.
  - *From now on:* pipeline checks use seeds 9000 and up only (the guide and the script's default seed are changed).
  - Setups, settings, number of attempts, outcome and reporting rule are unchanged.

## Secondary experiments

### E4. Within-policy upper bound
- **Question:** Inside one checkpoint or policy (5-fold stratified CV × 3 seeds), how much better is ML than the
  best rule? This is the best case.
- **Plot:** ROC-AUC per prediction time, best rule against gradient-boosted trees, one panel per checkpoint
  (Can 7–12) and per real-arm policy with enough of both outcomes, with fold spread.
- **Outcomes:**
    - The within-policy gain is much larger than the unseen-policy gain (E1, E2): the gap is the cost of a new
      policy, so recommend retraining per policy.
    - The two gains are similar: the monitor transfers.

Note, Nov 28 (Christia), written before E4 runs: how E4 is run, since the entry leaves these choices open.
- **Data.** Development data only: Can checkpoints 7, 9, 10, 12 (cheap and full sensors) and the 5 development real-arm
  policies; all have at least 15 successes and 15 failures. The lockbox is not read.
- **Within-policy model.** Gradient-boosted trees (task 07's LightGBM with the settings task 07 chose,
  `reports/task07/run_info_*.json`), refit inside one checkpoint or policy: 5-fold stratified by outcome, 3 seeds, out-of-fold
  scores. Nothing is tuned again inside the policy.
- **Rule.** The best rule at each time (validation detection, shared definitions), using its saved scores from
  `reports/predictions/`. A rule fits no weights, so its score is the same within and across policies.
- **Unseen-policy gain.** From the saved leave-one-policy-out files (M3_gbt and the same best rule), ROC-AUC computed inside
  each held-out policy, so both gains are measured on the same attempts and in the same way.
- **Test.** For each policy, gain = AUC(GBT) - AUC(best rule); difference = within-policy gain - unseen-policy gain,
  averaged over policies, with a bootstrap over attempts inside each policy (1,000 resamples). "Much larger" = difference
  at least 0.05 with its 95% interval above 0; otherwise "similar". Headline: Can at 2.25 s (cheap and full), real arm
  at 5 s; every time is plotted.
- Script: `scripts/e4_within_policy.py`, output `reports/e4/`.

### E5. Random split, shown once on purpose (shortcut demonstration)
- **Question:** How much does a random split overstate performance compared with leave-one-policy-out?
- **Plot:** ROC-AUC under random split against leave-one-policy-out, side by side, for Lift and Can.
- **Outcomes:**
    - A large gap (as on Lift, 0.90–0.95 against 0.31–0.64): confirms why only unseen-policy splits are used.
    - A small gap on Can: the policy shortcut is weaker there; report it, but no change to the protocol.

Note, Nov 27 (Christia), written before E5 runs: how E5 is run, since the entry leaves these choices open.
- **Data.** Lift is not in our data (its numbers above come from the earlier exploration), so E5 runs on Can, cheap
  and full sensors, development checkpoints 7, 9, 10, 12 only. The real arm (cheap, 5 development policies) is a
  secondary panel. The lockbox is not read.
- **Model.** Logistic regression only, C = 1, balanced class weights, scaling inside the training fold, nothing tuned,
  so the split is the only thing that changes. Features from `features/build.py`.
- **Splits.** Random: 5-fold stratified by outcome, 3 seeds. Leave-one-policy-out: as in every other entry.
- **Test.** Gap = pooled ROC-AUC (random) minus pooled ROC-AUC (leave-one-policy-out) on the same attempts, paired
  DeLong (shared definitions), once per seed. Headline: Can at 2.25 s, real arm at 5 s; other times are plotted.
- **"Large gap"** = at least 0.05 AUC with the 95% interval above 0 for all 3 seeds; otherwise "small gap". ROC-AUC
  inside each held-out policy is reported (the range quoted for Lift) but not tested.
- Script: `scripts/e5_random_split.py`, output `reports/e5/`.
- **Timing, stated openly.** This note was written at 15:07 on Nov 27, before E5 first ran (15:09), but that copy
  of the file was overwritten on the laptop before it was committed, so it was committed just after the run (2fa3e64),
  word for word as first written. Nothing in it was changed after seeing results. (This line was meant to be in
  2fa3e64 too but was lost the same way; added in the next commit.)

### E6. Shortcut controls: policy fingerprint, action ablation, progress-only model
- **Question:** Can a classifier tell which policy made an attempt from its first seconds? Does the monitor's
  score fall without action features, or with progress features only?
- **Plot:** Fingerprint accuracy per prediction time against chance (1/13 on Can, 1/7 on the real arm), before
  and after fixes. Detection at the operating point for full features, without actions, and progress-only.
- **Outcomes:**
    - Fingerprint well above chance and a large drop without actions: the monitor partly recognises policies.
      Leave-one-policy-out results are the honest ones, and a large drop goes in the limitations.
    - Fingerprint near chance and a small drop: the monitor reads behaviour, not identity.

Note, Nov 27 (Christia), written before E6 runs: how E6 is run, since the entry leaves these choices open.
- **Data.** Development policies only (Can checkpoints 7, 9, 10, 12; 5 real-arm policies), so chance is 1/4 on Can and
  1/5 on the real arm, not 1/13 and 1/7 (those count lockbox and unused policies, which are not read). Can cheap and
  full sensors, real arm cheap. Headline: Can 2.25 s, real arm 5 s; every prediction time is plotted.
- **Feature sets** (from `features/build.py`). All; no actions (Can `action*`; real arm `joint_cmd*` and `track_err*`,
  since tracking error carries the command); progress only (the `last` and `change` summaries of position channels:
  Can `eef_pos`, `gripper_qpos`, plus `can_pos`, `can_to_eef*` with full sensors; real arm `joint_pos`). "Before and
  after fixes" is read as these three sets.
- **Fingerprint.** Multinomial logistic regression (C = 1, balanced weights) predicts the policy; 5-fold stratified
  by policy, 3 seeds; balanced accuracy with a bootstrap interval. "Well above chance" = lower bound at least 2 x
  chance; "near chance" = upper bound at most 1.5 x chance; otherwise "in between".
- **Ablation.** Logistic regression with fixed settings (C = 1, balanced weights, nothing tuned) as a fast stand-in
  for the monitor; leave-one-policy-out with the threshold from inner folds at 5% (Can) / 10% (real arm) false alarms.
  "Large drop without actions" = all clearly beats no-actions (shared definition). Progress-only is compared with
  "matches". A random forest with fixed settings can be added (`--with-rf`) as a check; the verdict uses LR.
- **Verdict.** Both pre-written outcomes need both halves; anything else is reported as mixed, as it is.
- Script: `scripts/e6_shortcut_controls.py`, output `reports/e6/`.

### E7. Learning curve over number of training policies
- **Question:** Does unseen-policy detection keep rising with more training checkpoints (2, 4, 6, 8, 10)?
- **Plot:** Detection at 2.25 s and 5% false alarms against the number of training checkpoints, mean and
  spread over draws.
- **Outcomes:**
    - Still rising at 10: more policies would help; this is a data limitation.
    - Flat after a few: more policies would not help.
Note, Nov 25 (Christia): the learning curve uses 1, 2 and 3 training checkpoints instead of 2, 4, 6, 8 and 10, because only 4 development checkpoints remain after the Nov 25 checkpoint decision (7, 9, 10, 12), so at most 3 can train while 1 is tested. Written before any numbers were produced.
### E8. Class balance
- **Question:** With mostly-failure training data, which is best: no resampling with a validation threshold,
  class weights, or undersampling?
- **Plot:** PR-AUC and detection at the fixed false-alarm rate for the three options, per dataset.
- **Outcomes:**
    - Choose the best on validation folds only.
    - If all three are within each other's intervals, keep the simplest (no resampling).

### E9. Calibration
- **Question:** After Platt or isotonic calibration fitted inside training folds, does a predicted risk mean
  that risk, also on unseen policies?
- **Plot:** Reliability diagrams (within-policy and unseen policy), with Brier score and expected calibration
  error.
- **Outcomes:**
    - Well calibrated: risk percentages can be shown to operators, and the 9.1% cost threshold (1/11) is a valid
      sanity check.
    - Poorly calibrated on unseen policies: the dashboard shows risk bands, not exact percentages. A5, which
      depends on calibrated risk, is flagged.

### E10. ML ladder: does each step earn its place?
- **Question:** Does each model (M1 logistic regression → M2 random forest → M3 gradient-boosted trees, plus M4
  one-class and M5 sequence) beat the one below on validation folds, with the same 30-trial budget?
- **Plot:** Detection at the operating point per model and tier (cheap, full), with intervals, in ladder order.
- **Outcomes:**
    - A step that does not beat the one below is dropped, and the simpler model is kept.
    - M4 above M3 on unseen policies: success-only training generalises better.
    - M5 above M3: step order adds information beyond summaries.

### E11. Rules: which rule is strongest?
- **Question:** Tuned on training folds only, which of R0–R9, S1 and T1 is best at each prediction time, with
  and without task information?
- **Plot:** Detection at the operating point for every rule, sorted, per dataset and time. Separately, the best
  rule with and without per-task thresholds on the real arm.
- **Outcomes:**
    - The best rule is the baseline in E1–E3.
    - A large with-task vs without-task gap confirms that ML without the task must be compared with rules given
      the task.

### E12. Adaptive monitor, cost curve and decision table
- **Question:** At the same tracking budget, does the cost-based gate (A5) catch more failures than the
  uncertainty band (A1) and random requests (A3)? How much tracking does the monitor need to match the
  full-sensor model?
- **Plot:** Detection at 2.25 s and 5% false alarms against the share of attempts requesting tracking. Lines for
  A5, A1 and A3, with cheap-only and full-sensor as flat references.
- **Outcomes (decision table, with "clearly beats" and "matches" as defined above):**

| Result | Recommendation |
|---|---|
| Full clearly beats cheap-only, and A5 matches full at ≤ 30% tracking | Adaptive monitor (main hypothesis) |
| Full clearly beats cheap-only, but A5 needs > 70% tracking to match | Always-on tracking, with its cost stated |
| Full does not clearly beat cheap-only | Cheap-only monitor: tracking is not worth its cost here (a valid finding) |
| No ML model beats the best rule on unseen policies (E1, E2) | Deploy the best rule; per-policy monitor if ML wins within-policy (E4) |
| Offline gains but no picks-per-hour gain (E3) | Do not deploy; report why |

  Between 30% and 70% tracking, report the cost curve and use the cost score (E17) at 10 : 1 : 0.2 to choose.
  A5 not above A3: the gate adds nothing beyond spending budget.

### E13. Imperfect sensors (plan test 3)
- **Question:** With object-state noise, 100–300 ms delay and dropped frames (Task 02 wrapper) and small joint
  noise, does the adaptive monitor keep at least 90% of its clean detection rate?
- **Plot:** Detection at the operating point against noise level, delay and drop rate, one panel each, with the
  90% line.
- **Outcomes:**
    - At or above 90% at the realistic setting (middle of each range): pass.
    - Below: report the setting where it fails, and recommend the cheap-only fallback.

Note, Nov 27 (Christia), written before E13 runs: how E13 is run, since the entry leaves these choices open.
- **Monitors.** The camera is used by full-only (always-on tracking, E12's detection recommendation) and by the
  adaptive A1 band and A5 gate at tracking budgets of 10, 30 and 50 percent; cheap-only is reported as the fallback
  (only joint noise reaches it). A5 at its validation-chosen budget (0 percent, task 03) never uses the camera, so it
  keeps its detection trivially; it is reported but is not the test. Headline: full-only and A1 at 10 percent.
- **Models.** Task 03's random forests with task 02's parameters, trained on clean training checkpoints, with
  calibration and thresholds from clean validation folds. Only the held-out checkpoint's inputs are corrupted (the
  wrapper's rule). 2.25 s, 5 percent false alarms.
- **Clean reference.** The same attempts passed through the wrapper with every fault at zero, so a drop comes from the
  faults alone.
- **Missing frames.** Both wrapper modes. Headline "hold": the last frame is repeated, and the steps before the first
  frame are filled with the first frame received (it is known by T). "nan": summaries over the available frames only.
  An attempt with no camera frame before T falls back to the cheap risk (plan, section 11); the share is reported.
- **Pass.** Detection with faults divided by clean detection, same attempts, is at least 0.90 at the "realistic"
  setting, with a paired bootstrap interval. False-alarm rates with faults are reported too.

### E14. Latency (plan test 4)
- **Question:** Is the prediction time per step inside the Docker API on a laptop CPU under 10 ms?
- **Plot:** Histogram of per-step latency with median, 95th and 99th percentile marked, and the 10 ms and
  50 ms lines.
- **Outcomes:**
    - 99th percentile under 10 ms: pass.
    - Median under 10 ms but 99th above: pass, not conclusive; report the tail.
    - Median above 10 ms: fail; simplify the model or features.

### E15. Error analysis by failure type, and the label check
- **Question:**
    - Are the automatic failure types right? Task 06: 30 watched replays, 10 per type.
    - Which types does the monitor miss?
    - Does object state help more for "lifted then dropped" than for "never lifted"? This was predicted in
      advance.
- **Plot:** Agreement table, automatic type against watched type. Detection per failure type for cheap-only
  and full, with intervals. Five missed failures and five false alarms as case studies with risk curves and top
  sensors.
- **Outcomes:**
    - Agreement of 27 or more out of 30: use the automatic types.
    - Fewer: report per-type results only for the watched sample, and say so.
    - Full minus cheap larger for "dropped" than for "never lifted": prediction confirmed. Otherwise, rejected.

### E16. Is the warning early enough?
- **Question:** For caught failures, is the lead time (failure time minus alarm time) at least the abort time
  measured in Task 05?
- **Plot:** Cumulative share of caught failures against lead time, with the measured abort time as a vertical
  line, ML against best rule.
- **Outcomes:**
    - The share to the right of the line is the "saved share" used by the deployment bar (E18).
    - Under 50%: alarms come too late to save most failures, and that is the headline limitation.
    - On the real arm the failure moment is not recorded (failures run until the operator stops them). There, lead
      time is measured on Can only, and the real arm uses time saved = attempt length − alarm time, labelled as an
      upper bound.

Note, Nov 28 (Christia), written before E16 runs: how E16 is run, since the entry leaves these choices open.
- **Data.** Development data only, unseen-policy folds (the saved prediction files). The lockbox is not read.
- **Monitors and alarm time.** The selection memo's choices at the headline check, which is the only check the frozen
  monitors make: Can 2.25 s, cheap sensors R11 (deployed) against M5_sequence (best ML), full sensors M2_rf (deployed)
  against R5 (best rule); real arm 5 s, M3_gbt_grip against R1. Alarm = score above the 5% (Can) or 10% (real arm)
  threshold from the validation folds. Alarm time = the check time.
- **Failure moment on Can.** "Lifted then dropped": the first step after the can's highest point at which it is back
  within 2 cm of its resting height or 8 cm below its highest point (task 01's own rule, `scripts/clean_eda.py`).
  "Never lifted" and "lifted, not placed": nothing irreversible happens before the attempt ends, so the failure moment
  is the end of the attempt (step 150, 7.5 s); this is reported separately and labelled an upper bound, as on the real
  arm. Lead time = failure moment − alarm time.
- **Abort time.** The median measured stop time (hold, then return home) from task 05's loop (Rasha's
  `sim/stop_and_retry.py`, run by Abdallah). Until it exists, results are shown for 0.5, 1, 2, 3 and 4 s and marked
  provisional; if task 05 is a no-go, 2 s is used (the offline estimate's default), and the report says so.
- **Outcome.** Saved share = share of caught failures with lead time at least the abort time, with a bootstrap 95%
  interval; also saved share x detection = share of all failures caught early enough (the number the deployment bar
  E18 needs). Headline: dropped failures on Can (the only type with a real failure moment). Under 50% saved: the headline
  limitation, as the entry says.
- Script: `scripts/e16_lead_time.py`, output `reports/e16/`.

### E17. Cost score and its sensitivity
- **Question:** What share of the no-monitor cost does each approach remove, at 10 : 1 : 0.2 and 5%, 10% and
  20% failures? Does the ranking hold over the weight grid?
- **Plot:** Cost saving against missed-failure weight (3–50, log axis), one line per approach, at 5% failures
  and tracking 0.2. A small table for the other failure rates and tracking weights.
- **Outcomes:**
    - Same ranking for every missed-failure weight from 5 to 20: the conclusion is robust.
    - The ranking flips inside that range: report the crossover weight, and that the recommendation depends on
      the cell's reset cost.

### E18. Deployment bar verdict
- **Question:** Does the recommended monitor prevent at least 12 resets per shift with at most 6 false alarms per
  hour in the reference cell (300 attempts per hour, 5% failures, 8-hour shift)?
- **Plot:** Detection against false-alarm rate with the pass region shaded (`reports/problem/deployment_bar.png`)
  and the monitor's lockbox point with its 95% box. Beside it, a table of resets prevented per shift, false alarms
  per hour and net minutes per shift.
- **Outcomes:**
    - The verdict comes from `evaluation.costs.bootstrap_bar`, using the saved share from E16:
        - **Clear pass:** recommend deployment in such a cell.
        - **Pass, not conclusive:** recommend a supervised pilot, not deployment.
        - **Fail:** not worth deploying as is; state which of X or Y failed.
    - Fixed now: a fail on Y with a pass on X means the monitor needs a slower cell or a stricter threshold. It
      does not mean it is useless.

### E19. Real arm, unseen task: leave-one-task-out - added Nov 25, before any result, at Abdallah's request
- **Question:** On the development policies, does the ML monitor (cheap sensors, no task input) still catch failures at 5 s with 10 percent false alarms on a task it never trained on, compared with the best rule?
- **Folds:** `fold_task` in `data/splits/armnetbench_splits.csv`, development rows only. Thresholds are chosen on the training tasks only. The best rule uses one threshold pooled over its training tasks, because a per-task threshold cannot be tuned for a task it has never seen.
- **Plot:** Detection at 5 s and 10 percent false alarms per held-out task, ML against best rule, with bootstrap intervals. A task with 0 successes shows detection only; the data card lists which ones.
- **Outcomes:** Close to the leave-one-policy-out development result: the monitor carries over to new tasks. Much lower: a new task needs some examples first; say so in the limitations. Secondary experiment; the lockbox is not used.

### E20. Per-policy normalisation of the features - added Nov 26, before running it (Abdallah)
- **Why:** Task 07 (GBT, development data) found that one threshold does not carry over between policies: at 5 s
  and 10 percent false alarms, detection per held-out policy ranged from 19 to 67 percent and Diffusion had 38
  percent false alarms. Each policy moves in its own style, so "unusual" for one policy is normal for another.
- **Change (one variant only):** before the model, each feature is rescaled within its own policy (Can: checkpoint)
  as (value - median) / interquartile range, using that policy's development attempts still running at the
  prediction time. No labels are used, so a new policy needs only a batch of its own unlabelled attempts. This is
  transductive (the held-out policy's own unlabelled attempts set its scale); the report says so. Everything else
  is unchanged: same GBT, same 30 Optuna trials, same folds, thresholds and calibration from validation folds.
  Model name `M3_gbt_pnorm`.
- **Question:** At 5 s and 10 percent false alarms (Can: 2.25 s, 5 percent), does `M3_gbt_pnorm` catch more failures
  than `M3_gbt` on unseen policies, and does the spread of false alarms across policies shrink?
- **Plot:** Detection and false-alarm rate per held-out policy, M3_gbt against M3_gbt_pnorm; paired bootstrap of the
  detection difference.
- **Outcomes:** Interval above 0: the gain is real on development data; the selection memo may choose it, and the
  lockbox (opened once, Dec 1) tests it. Includes 0 or below: keep M3_gbt and report the null result. No other
  normalisation variants are tried, so the lockbox is not overfitted by repeated attempts. Secondary experiment.

### E21. Gripper features (real arm) - added Nov 26, before running it (Abdallah)
- **Why:** In task 07 (GBT, development data) the strongest SHAP signal on the real arm was the gripper's tracking
  error (`track_err5`, command minus position), but the shared features only summarise the whole prefix (last,
  mean, std, min, max, change), so *when* the gripper acted and what it is doing *now* are lost.
- **Change (one fixed set, real arm only, cheap sensors):** add 8 features of the gripper (joint 5: command c,
  position p, error e = c - p) from the first T steps only, on top of the shared ones. With w = the last 20 steps
  (1 s) and k = the step where the command changed most (the grasp):
  G1-G3 mean, max |.| and std of e over the last 1 s; G4 mean |change in p| over the last 1 s (is it moving);
  G5 mean |change in c| over the last 1 s; G6 k / T (when it grasped); G7 mean |e| from k to T (error kept after the
  grasp: holding or stuck); G8 p at T minus p at k (how far it closed after the grasp).
  Everything else as M3_gbt: 30 Optuna trials, folds, thresholds and calibration from validation folds. Model name
  `M3_gbt_grip`. No other feature sets are tried.
- **Question:** At 5 s and 10 percent false alarms, does `M3_gbt_grip` catch more failures than `M3_gbt` on unseen
  policies? Also reported at 2, 4, 6, 8 s.
- **Outcomes:** Paired interval above 0 at 5 s: keep it as a candidate for the selection memo (the lockbox tests it
  once). Includes 0 or below: keep M3_gbt and report the null result. Secondary experiment.

### E22. Majority vote of LR, RF and GBT+gripper (real arm) - added Nov 26, before running it (Abdallah)
- **Change (one fixed version):** alarm when at least 2 of the 3 models alarm, each at its own threshold chosen
  on validation folds (M1_logreg and M2_rf with their chosen balance, M3_gbt_grip from E21). No new fitting, so no
  new validation is needed. Real arm, all prediction times, 10 percent false-alarm thresholds.
- **Question:** At 5 s, does the vote catch more failures than M3_gbt_grip alone? Its false-alarm rate is not
  fixed by construction, so detection and false alarms are both reported; a gain only counts if the false-alarm
  rate stays at or below M3_gbt_grip's.
- **Outcomes:** Paired detection interval above 0 with no more false alarms: candidate for the selection memo.
  Otherwise keep M3_gbt_grip. Secondary experiment.

### E23. Ten-attempt setup on each new robot (real arm) - added Nov 26, before running it (Abdallah)
- **Scenario (labelled separately from the main result):** a factory records a few successful attempts of a new
  robot before relying on the monitor. M3_gbt_grip's scores are unchanged; only the alarm threshold of each
  held-out policy is reset from 10 of its own successful attempts (alarm if score > the 90th percentile of those
  10), instead of the threshold from the training policies.
- **Evaluation:** the 10 setup attempts are drawn at random from that policy's successes (50 draws, seed 490) and
  removed from its test attempts; detection and false-alarm rate are averaged over the draws and compared with
  the training-policy threshold on the same remaining attempts. Real arm, 5 s (other times secondary).
- **Question:** Does the false-alarm rate per policy move closer to the 10 percent target (Diffusion was 32
  percent with M3_gbt_grip), and what happens to detection?
- **Outcomes:** reported as "with a 10-attempt setup per new robot", never as the main result. Secondary.

### E24. Gripper features for every model: a fair ML ladder (real arm) - added Nov 27, before running it (Christia; agreed with Abdallah)
- **Why:** E21 added the 8 gripper features to GBT only, so `M3_gbt_grip`'s lead over `M1_logreg` (+9.0 points) and
  `M2_rf` (+11.2) mixes two changes, the model and the features. E10's rule (keep the simplest model that matches the
  best) only works if every model gets the same inputs. No logistic regression or random forest with these features
  has been fitted or scored before this entry.
- **Change (one fixed set, real arm only, cheap sensors):** the same 8 features as E21 (`gripper_features()` in
  `scripts/task07_gbt.py`, unchanged), added to the shared features for logistic regression and random forest.
  Everything else as in task 02: frozen splits and unseen-policy folds, 30 Optuna trials, the three class-balance
  options compared at 5 s on validation folds (that choice used at the other times), thresholds and calibration from
  validation folds only. Model names `M1_logreg_grip` and `M2_rf_grip`. No other feature set or model is tried.
- **Questions (5 s, 10 percent false alarms; 2, 4, 6 and 8 s also reported):**
    1. Does each model gain from the gripper features (`M1_logreg_grip` vs `M1_logreg`, `M2_rf_grip` vs `M2_rf`)?
    2. Gripper ladder: does `M3_gbt_grip` still beat `M1_logreg_grip` and `M2_rf_grip`, or does a simpler model match it?
- **Selection (dated note to the selection rules R1-R3 in `scripts/select_and_freeze.py`, written before E24 runs):**
  on the real arm the candidates are `M1_logreg`, `M2_rf`, `M3_gbt` and, from E21 and E24, `M1_logreg_grip`,
  `M2_rf_grip`, `M3_gbt_grip`. Ladder order for R3, simplest first:
  `M1_logreg < M2_rf < M3_gbt < M1_logreg_grip < M2_rf_grip < M3_gbt_grip`. Why the gripper models come after every
  plain model: the 8 features were designed after looking at development results (E21 came from task 07's SHAP), so
  adding them is the larger and less tested step. The chosen model is then compared with the best rule under R5, as
  before. The simulator is unchanged (the gripper features are defined for the real arm only).
- **False alarms:** the test-fold false-alarm rate and its interval are reported next to detection for every model
  and for the best rule. If the chosen model's interval lies above the 10 percent target, the memo states that next
  to the R5 verdict (Abdallah reports `M3_gbt_grip` at 13 percent vs R1's 10 percent at 5 s).
- **Outcomes:**
    - `M1_logreg_grip` or `M2_rf_grip` matches `M3_gbt_grip`: the simpler model is chosen, and the gain is credited to
      the features, not to GBT.
    - Neither matches: `M3_gbt_grip` earns its place, and E10 reports that GBT helps only with the gripper features.
    - No model with gripper features beats the best rule: the real-arm recommendation stays "deploy the rule".
    - Stated with every result: the gripper features were chosen on development data (E20 failed, E21 worked), so the
      development gains may be optimistic; the lockbox (2 unseen policies, opened once) is the honest test.
  Secondary experiment.
