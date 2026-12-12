# Final model: hand-set antepartum risk score for ventilation > 6 h

## What it does
`weights.py` builds a small model with one hidden layer (H = 6). Every weight is set by hand from published
perinatal epidemiology; nothing is fitted. Only `logits[1]` (ventilated) is nonzero, so the score is a
log-odds-like sum of risk contributions. Prolonged neonatal ventilation mostly follows preterm birth, respiratory
distress syndrome or a compromised baby, so the weights encode the antepartum risk factors for those outcomes.

Linear terms (log-odds per standardized unit, converted from an assumed odds ratio for the 0/1 or count variable):
- Pre-pregnancy diabetes: OR about 2.7 (+1.0 log-odds for a diabetic mother; a value of 1 sits at z of about 9.5)
- Pre-pregnancy hypertension: OR about 2.0 (+0.7; z of about 6.0)
- Prior fetal deaths: OR about 1.7 per death
- Prior other terminations: small positive effect (0.06 per SD)
- Missing BMI: +0.25 (unreported data tends to go with poorer care and documentation)

Hinge (ReLU) units for non-linear effects, with knots converted to z-scores under an assumed 2022 mean and SD
(age 29.6 ± 5.8, BMI 27.7 ± 6.9, prior live births 1.1 ± 1.3; these assumptions match the percentiles in TASK.md):
- Maternal age above 35 (+0.35 per SD) and below 21 (+0.25 per SD): U-shaped age risk
- BMI above 25 (+0.18 per SD, obesity gradient) and below 18.5 (+0.30 per SD, underweight)
- Nulliparity (+0.25 per SD below 0.5 prior live births) and grand multiparity (+0.12 per SD above 3)

The other missingness indicators are always 0 in training and get weight 0.

## Why I expect it to work
These are well-established, stable associations: pregestational diabetes and chronic hypertension raise the risk
of preterm delivery and respiratory morbidity, and so do prior fetal loss, extremes of maternal age and extremes
of BMI. None of them depends on a single year's coding, so the ranking should carry over to 2024. The ceiling is
low, though. Without gestational age, plurality or delivery information, most of the risk is invisible before
labour, so an AUROC only modestly above 0.5 is the realistic expectation.

## Dev results (2023, 35,702 births, 796 positive)
- Final model (sha256 249b91bb8bf1): **AUROC 0.5730** (accuracy 0.2019, sensitivity 0.845, specificity 0.187
  at the default threshold of 0. These threshold-based numbers don't matter for AUROC.)
- One variant with a stronger diabetes effect (OR 3.7) and a stronger nulliparity effect (0.45) scored AUROC 0.5728.
  That is within noise (SE about 0.01), so I kept the original weights from my priors rather than tune on dev.

I used 2 of the 10 dev evaluations.
