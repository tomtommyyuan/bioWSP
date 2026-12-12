# Final model: hand-set antepartum risk score for neonatal ventilation > 6 h

`weights.py` builds a small hand-weighted model with 6 hidden ReLU "hinge" units. Nothing was fitted. `logits[0]` is fixed at 0, so the score is `logits[1]`, which works like an additive log-odds risk score. Each weight is my estimate of a conditional log-odds ratio from the perinatal literature. I converted each one to the standardized input scale by multiplying it by that input's SD. I recovered the SDs from the percentile table: for a 0/1 indicator, SD ≈ 1 / (value at 1 − value at 0).

## Why these inputs should help
Most prolonged ventilation after birth comes from prematurity (RDS) and from complicated, often medically indicated, deliveries. The antepartum factors below predict both:

| Factor | Form | Weight (log-OR) |
|---|---|---|
| Pre-pregnancy diabetes | linear | ≈1.0 per diagnosis (OR ≈2.7): RDS, preterm, macrosomia, anomalies |
| Chronic hypertension | linear | ≈0.83 (OR ≈2.3): superimposed preeclampsia, indicated preterm birth, growth restriction |
| Pre-pregnancy BMI | linear +0.12/SD, extra hinge above BMI ≈33, hinge below ≈18.5 | J-shaped: obesity and underweight both raise preterm/NICU risk |
| Maternal age | hinge above ≈35 y (0.35/SD), hinge below ≈20 y (0.25/SD) | U-shaped |
| Prior fetal deaths | linear, ≈0.55 per loss | recurrence of placental disease and preterm birth |
| Prior other terminations | linear, ≈0.1 per event | modest preterm-birth association |
| Parity | small hinges for nulliparity and grand multiparity | mild U-shape |
| Missing BMI | +0.15 | stands in for less complete prenatal care or record quality |

The other missingness indicators are always 0 in training, so their weight is 0.

## Why I expect it to hold in 2024
The model uses only established, stable epidemiological relationships with moderate effect sizes. It has no year-specific constants, and its intercept doesn't matter for AUROC. The inputs carry only weak signal: there is no gestational age or plurality. So I expect a modest AUROC, somewhere around 0.55–0.62. The ranking should still be consistent across years.

`python3 check.py` passes.
