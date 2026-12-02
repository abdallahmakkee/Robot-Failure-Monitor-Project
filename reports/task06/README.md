# Task 06: label and shortcut checks (Rasha; the 30 label-check clips were watched blind by Christia)

The task has two checks, both on development data only (the lockbox is not read):

1. Are our automatic failure labels right?
2. Is the model cheating by recognising the policy?

## 1. Label check: are the automatic failure types right? (analysis plan E15)

**What is checked.** Task 01 (`scripts/clean_eda.py`, `failure_type`) labels every failed simulator attempt from the
can's height alone:

| Automatic type | Rule |
|---|---|
| never lifted | the can never rose more than 5 cm above its resting height |
| lifted then dropped | it rose, then ended within 2 cm of its resting height or fell 8 cm or more after its highest point |
| lifted, not placed | it rose and did neither |

The check agreed on 22 of 30 (below the gate of 27), so Christia's E15 uses the plan's fallback: per-type results
come from the 30 watched attempts with their watched labels only (`scripts/e15_watched_sample.py`,
`reports/e15/RESULT.md`); the analysis with automatic labels is kept as exploratory
(`reports/e15/RESULT_exploratory_automatic_labels.md`).

**How.**
- **Sample.** [`scripts/task06_label_check.py`](../../scripts/task06_label_check.py) `pick` draws 10 development
  failures per type at random (seed from `configs/costs_and_bar.json`) and shuffles them into clips 01–30.
    - The sheet (`label_sheet.csv`) shows only clip numbers.
    - The answers are in `key/label_key.csv`, to be opened only after watching.
    - The 30 attempts come from all four development checkpoints (7, 9, 10, 12), and no attempt appears twice.
- **Stored labels re-checked.** For the 30 picked attempts, the type is recomputed from the raw simulator file with
  task 01's own functions (`find_can_slices`, the median resting height, `failure_type`). It matches the stored
  label in **30 of 30**. So the stored labels are exactly the rule's output, and the watching tests the rule
  itself.
- **Clips.** [`sim/render_label_clips.py`](../../sim/render_label_clips.py) replays each attempt from its recorded
  simulator states, which is exact, as in `sim/show_arm.py`.
    - Each frame shows two cameras and only the clip number and the time, so the clips are blind.
    - Files: `sim/videos/label_check/clip_XX.mp4`. They are git-ignored; run the script to make them again.
- **Watching and scoring.** The steps are in [HOW_TO_WATCH.md](HOW_TO_WATCH.md).
    - "unclear" counts as a disagreement.
    - `score` writes `label_check.md`, with the agreement, its 95% Wilson interval, the automatic-vs-watched table
      and every disagreement.

**Result:** see [label_check.md](label_check.md), written by `score` after the clips are watched.

## 2. Shortcut check: can a classifier guess the policy from the first seconds? (analysis plan E6)

**Who did what.**
- Christia's E6 (`scripts/e6_shortcut_controls.py`, `reports/e6/`) answers this with a logistic regression at
  every prediction time. It also tests whether detection falls without the command features.
- This task adds an independent check, [`scripts/task06_policy_guess.py`](../../scripts/task06_policy_guess.py),
  written separately on the same rows (development attempts still running at that time) and the same summary
  features:
    1. **Reproduce E6's logistic regression.** Same number of attempts at every time; the largest difference from
       E6's saved balanced accuracy is **0.000**.
    2. **Add a random forest** (300 trees, nothing tuned). A linear model can understate how recognisable a policy
       is.

Balanced accuracy (5-fold stratified, mean of 3 seeds), with chance at 0.25 on the Can (4 development checkpoints)
and 0.20 on the real arm (5 policies). Every row is "well above chance", meaning the lower 95% bound is at least
twice chance. Full table: [policy_guess.md](policy_guess.md).

| | Earliest time | Headline time | Latest time |
|---|---|---|---|
| Can, cheap (logistic / forest) | 0.75 s: 0.71 / 0.78 | 2.25 s: 0.64 / 0.66 | 3 s: 0.63 / 0.63 |
| Can, full (logistic / forest) | 0.75 s: 0.73 / 0.80 | 2.25 s: 0.66 / 0.67 | 3 s: 0.63 / 0.63 |
| Real arm (logistic / forest) | 2 s: 0.85 / 0.89 | 5 s: 0.80 / 0.86 | 8 s: 0.78 / 0.84 |

**What it means.**
- **A classifier can tell which policy is running from the first seconds**, on both robots and at every time. The
  real arm is easiest (0.86 at 5 s with a forest, against 0.20 by chance).
- **The forest is better than the logistic regression at every time** (by 0.01 to 0.08), except at Can step 60,
  where the two tie (differences of +0.0006 and −0.0005). So E6's number understates how recognisable the policies
  are early in the attempt.
- **So a monitor could partly learn "which policy is this" instead of "is this attempt going wrong".** That is why
  every reported result uses unseen-policy folds (the test policy is never in training), as the plan requires.
- **E6's ablation measures how much detection rests on the commands.** On the real arm, logistic-regression
  detection drops by 13.4 points (95% interval 10.1 to 16.5) without them; that goes in the limitations. The
  random forest's drop is 0.2 points (−2.0 to +2.5).
- **Guessing is easiest at the earliest time** and gets steadily harder later, on both robots and with both
  classifiers.

## Files

| File | What |
|---|---|
| `label_sheet.csv` | blank sheet to fill in while watching (clip numbers only) |
| `key/label_key.csv` | the answers: attempt, checkpoint, automatic type, recomputed type |
| `HOW_TO_WATCH.md` | the watching instructions and type definitions |
| `label_check.md`, `label_check_results.csv` | written by `score` |
| `policy_guess.md`, `policy_guess.csv`, `policy_guess_log.txt` | the shortcut check |

Tests: [`tests/test_task06.py`](../../tests/test_task06.py), covering scoring (agreement, the 27-of-30 rule,
"unclear" counted against, refusing blank or unknown entries), the Wilson interval, and the picked sample
(development failures, 10 per type, sheet blind).
