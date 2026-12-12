# Final model: hand-set risk score for >6 h assisted ventilation (antepartum inputs only)

## What it does
`weights.py` builds a small additive log-odds score. All of it sits on `logit[1]` (`logit[0]` = 0). It has a linear part
plus 6 ReLU "hinge" units that capture U-shaped effects. All weights are set by hand from published perinatal risk
knowledge. Nothing was fitted.

Each 0/1 indicator is standardized, so its weight is given per standard-deviation unit. The weights were chosen so that
the indicator going from 0 to 1 adds roughly the log-odds below. I read the scale of each indicator from the percentile
table in TASK.md.

| input | effect (log-odds) | rationale |
|---|---|---|
| RF_PDIAB (pre-gestational diabetes) | ~ +1.4 | fetal macrosomia, delayed lung maturity, preterm delivery, RDS |
| RF_PHYPE (chronic hypertension) | ~ +1.0 | superimposed preeclampsia, iatrogenic preterm birth, growth restriction |
| PRIORDEAD (each prior fetal death) | ~ +0.47 | marker of placental and obstetric risk, recurrence |
| PRIORTERM | +0.06 per SD | prior losses or terminations: mild preterm risk |
| BMI | +0.12 per SD, plus a hinge for BMI ≳ 34 and one for underweight | obesity leads to diabetes, hypertensive disorders and preterm birth; underweight leads to preterm birth |
| MAGER | +0.05 per SD, plus hinges for age ≳ 38 (+0.30/SD) and age ≲ 20 (+0.15/SD) | U-shaped maternal-age risk, steeper at advanced age |
| PRIORLIVE | nulliparity hinge (~ +0.14), grand-multiparity hinge | first pregnancies carry more preeclampsia risk; grand multiparity carries more preterm risk |
| missing__BMI | +0.15 | missing data tends to go with poorer prenatal care or reporting |

## Why it should work in 2024
Ventilation for more than 6 hours is driven mostly by preterm birth and by neonatal complications that happen during
labour or after birth, and none of these are inputs. So only a modest AUROC is achievable. The score contains only
risk directions that are well established and stable across years, with no year-specific values, so it should transfer
to the 2024 test set about as well as it does to the 2023 dev set.

## Dev results (2023, 35,702 births, 796 positive)
I used 3 of the 10 allowed dev evaluations:
1. First model: AUROC **0.5743**
2. Same model with the nulliparity hinge removed: AUROC 0.5735, so I put the hinge back.
3. First model with stronger diabetes and hypertension weights (the final model): AUROC **0.5742**

The three results differ by less than the sampling noise (the standard error is about 0.01). I stopped tuning at that
point so the model would not overfit the dev set. The final model is version 3, because its weights fit the literature
better.
