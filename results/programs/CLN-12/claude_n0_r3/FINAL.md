# Hand-set model: ventilation > 6 h from antepartum maternal variables

## What it does
`score` = an additive log-odds risk score (only `logits[1]` is non-zero). All weights are hand-chosen
from published perinatal epidemiology, after converting each input's z-score back to its approximate raw
scale (age about 29.5 ± 5.8 y, BMI about 27.5 ± 6.8; for the binary indicators, the gap between yes and no is
read from the 99th percentile in TASK.md).

Linear terms (log-odds change for a "yes" or for one event, relative to the median mother):
| input | effect | rationale |
|---|---|---|
| pre-pregnancy diabetes | +1.04 (OR ≈ 2.8) | prematurity, delayed lung maturation / RDS, macrosomia |
| pre-pregnancy hypertension | +0.78 (OR ≈ 2.2) | superimposed pre-eclampsia, early iatrogenic delivery, FGR |
| prior fetal death (per event) | +0.53 (OR ≈ 1.7) | recurrence of preterm birth / stillbirth risk |
| prior other terminations (per event) | ≈ +0.08 | modest link to later preterm birth |
| BMI | +0.07 per SD | obesity → diabetes, pre-eclampsia, NICU admission |
| missing BMI / other fields | +0.15 / +0.10 | missing data tracks lower-quality care and reporting |

Hinge (ReLU) units, H = 6, for U-shaped effects:
- advanced maternal age (≥ ~35, which also stands in for IVF twins): age 40 → +0.37
- teen mother (≤ ~22): age 16 → +0.15
- obesity class II+ (BMI ≥ ~33) and underweight (BMI ≤ ~19): BMI 45 → +0.41 in total
- nulliparity (+0.10) and grand multiparity (4 or more prior live births)

## Why I expect it to work
Needing ventilation for more than six hours is driven mainly by preterm birth, and after that by
diabetic-pregnancy lung problems and growth restriction. Before labour, the strongest known predictors of
these are pre-existing diabetes, chronic hypertension, a prior stillbirth, and extremes of maternal age and
BMI. The model ranks births by these factors with effect sizes close to the literature. The relationships are
biological and stable over time, so the ranking should hold up in 2024.

## Expected performance
With only these 13 inputs, a modest AUROC of about 0.55–0.62 is the realistic range. This range is my own
estimate, not a measured result: I had no data and there was no feedback before the hidden test.

## Testing
`check.py` passes. `probe.py` prints the score changes on hand-built profiles that are listed above.
