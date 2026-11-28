# Task 06: label check of the automatic failure types (simulator, development data)

30 development attempts, 10 per automatic type, chosen at random (seed 490), replayed from the recorded simulator states and watched blind: the clips show no label, in random order, and the sheet does not show the automatic type. 'unclear' counts as a disagreement.

**Agreement: 22 of 30** (73%, 95% Wilson interval 56%-86%). Plan rule (E15): report per-type results only for the watched sample, and say so (agreement below 27 of 30).

Stored labels re-computed from the raw can height with task 01's rule: 30 of 30 match.

## Automatic type (rows) against watched type (columns)

| automatic \ watched | never lifted | lifted then dropped | lifted, not placed | success | unclear |
|---|---|---|---|---|---|
| never lifted | 10 | 0 | 0 | 0 | 0 |
| lifted then dropped | 2 | 4 | 4 | 0 | 0 |
| lifted, not placed | 2 | 0 | 8 | 0 | 0 |

## Per automatic type

| type | agree | of |
|---|---|---|
| never lifted | 10 | 10 |
| lifted then dropped | 4 | 10 |
| lifted, not placed | 8 | 10 |

## Disagreements

| clip | attempt | checkpoint | automatic | watched | can max lift (m) | what happened |
|---|---|---|---|---|---|---|
| clip_03 | demo_2834 | 9 | lifted then dropped | lifted, not placed | 0.253 | grabbed and lifted, missed the target at 3 s, ends resting on the wooden corner in the centre of the dark bin |
| clip_04 | demo_3264 | 10 | lifted, not placed | never lifted | 0.092 | never gripped; at 3 s the arm shoved the can up and pushed it; ends on its side on the wooden edge of its correct compartment |
| clip_08 | demo_2915 | 9 | lifted, not placed | never lifted | 0.152 | never gripped; arm pinned the can against the tray edge, can flew up and landed on the arm; ends resting on the arm |
| clip_13 | demo_2385 | 7 | lifted then dropped | lifted, not placed | 0.299 | grabbed and lifted, carried to directly above the target; arm shakes but never places it; ends still held above the target |
| clip_16 | demo_3288 | 10 | lifted then dropped | lifted, not placed | 0.458 | grabbed and lifted, lowered very close to the target surface but never released; ends still held |
| clip_18 | demo_2336 | 7 | lifted then dropped | never lifted | 0.060 | never gripped; arm pressed the can into the tray corner, can flew up into the air; ends on the ground, outside the tray |
| clip_22 | demo_3250 | 10 | lifted then dropped | never lifted | 0.060 | several failed grabs; one poor grip raised it barely at all, then dropped it; ends on its side on the tray  |
| clip_27 | demo_2348 | 7 | lifted then dropped | lifted, not placed | 0.307 | grabbed and lifted, carried above the target near its corner; ends still held above the target |
