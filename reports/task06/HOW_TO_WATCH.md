# Label check: how to watch the 30 clips (task 06)

The clips are 30 recorded **failures** of the simulator robot (development data only). Each clip shows two cameras
side by side: **angled** (left) and **level** (right). On screen you see only the clip number and the time. Each clip
is 150 steps, so 7.5 seconds.

**Do not open `reports/task06/key/` before you have finished.** It holds the automatic labels, and seeing them first
would make the check meaningless.

## The scene

- The red can starts in the **light wooden bin** on the left.
- The robot's job is to pick it up and put it in the matching compartment of the **dark bin** on the right.
- Every clip here is a recorded failure, so the can never ends up where it should.

## For each clip, choose one `watched_type`

| watched_type | Choose it when |
|---|---|
| `never lifted` | The can never clearly leaves the floor of the light bin. It may be pushed, slide or tip over, but the gripper never raises it. |
| `lifted then dropped` | The gripper clearly raises the can. Then the can comes back down (it slips out, falls, or is let go) and is not held at the end. |
| `lifted, not placed` | The gripper clearly raises the can, and at the end the can is still held up, or resting somewhere above a bin floor, but not in the right compartment. |
| `success` | The can ends in the right compartment of the dark bin. This should not happen here; if it does, choose it. |
| `unclear` | You cannot tell. It counts as a disagreement, so use it only when you really cannot decide. |

## Steps

1. Open `reports/task06/label_sheet.csv` (Excel is fine). It has one row per clip, in the clips' order.
2. Open the clips: `sim/videos/label_check/clip_01.mp4` … `clip_30.mp4`. Pausing and replaying are fine. Watch each
   clip to the end, because a can can be dropped late.
3. For each row, fill in:
    - `watched_type`: exactly one of the five words above;
    - `sure`: `yes` or `no`;
    - `what_happened`: a few words, for example "slipped out at 4 s, fell into the light bin".
4. Save the file as CSV, keeping the same columns and the same file name.
5. Score it (project environment):
   ```
   python scripts/task06_label_check.py score
   ```
   This writes `reports/task06/label_check.md`: the agreement, the table of automatic vs watched types, every
   disagreement, and the plan's verdict.

## The plan's rule (E15, fixed before the check)

- **27 or more of 30 agree:** the automatic failure types are used.
- **Fewer than 27:** per-type results are reported only for the watched sample, and the report says so.
