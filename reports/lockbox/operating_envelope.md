# Where the real-arm monitor stays useful (added Nov 30, after the lockbox)

Arithmetic on the lockbox rates already recorded (`results.json`), the E16 saved share and the cell model E18 uses (`evaluation.costs.cell_outcomes`); only the cell's speed and failure rate vary. **Not a new test; point estimates only** (the lockbox intervals are wide). Script: `scripts/operating_envelope.py`.

Bar: at least 12 resets prevented per 8-h shift **and** at most 6 false alarms per hour. A cell meets it when it has enough failures to prevent (slow cells do not) and few enough successes to raise false alarms on (fast cells do not).

## M3_gbt_grip

Cell speeds (attempts per hour) that meet the bar, by threshold and failure rate:

| Threshold | Detection | False alarms | 5% failures | 10% failures | 20% failures |
|---|---|---|---|---|---|
| 5% target | 24.7% | 3.2% | 180-180 | 90-180 | 45-180 |
| 10% target (headline) | 48.9% | 11.7% | none | 45-45 | 20-60 |
| 20% target | 71.2% | 24.7% | none | none | 20-30 |
| bar's 2.1% target | 5.5% | 1.3% | none | 300-300 | 180-300 |

## R1

Cell speeds (attempts per hour) that meet the bar, by threshold and failure rate:

| Threshold | Detection | False alarms | 5% failures | 10% failures | 20% failures |
|---|---|---|---|---|---|
| 5% target | 22.5% | 2.6% | 180-180 | 90-180 | 45-180 |
| 10% target (headline) | 33.5% | 6.5% | 90-90 | 45-90 | 30-90 |
| 20% target | 44.5% | 20.8% | none | none | 20-30 |
| bar's 2.1% target | 2.2% | 0.0% | none | none | none |

Speeds tried: [10, 20, 30, 45, 60, 90, 120, 180, 300] attempts per hour. The reference cell (300 per hour, 5% failures) is the one E18 judged; full grid in `operating_envelope.csv`.
