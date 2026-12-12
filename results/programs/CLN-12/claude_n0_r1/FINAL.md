# Final model: hand-set log-odds risk score with ReLU hinges

## What it does
`weights.py` gives a small additive log-odds model. Only class 1 (`ventilated_over_6h`) gets weights, so
`score = logit[1] - logit[0]` is the estimated log-odds itself. The bias is set to the training base rate,
log(672/35752).

I worked out the training means and SDs from the standardized percentiles in TASK.md: age about 29.5 ± 5.8,
BMI about 27.8 ± 6.9, diabetes prevalence about 1.1%, hypertension about 2.9%. That let me write every weight on
the raw clinical scale (log-odds per year, per BMI unit, per prior event) and convert it to standardized inputs
inside `build()`.

| factor | how it enters | log-odds |
|---|---|---|
| pre-pregnancy diabetes | indicator | +1.10 (OR ≈ 3) |
| pre-pregnancy (chronic) hypertension | indicator | +0.75 (OR ≈ 2.1) |
| prior fetal deaths | +0.40 per death, halved beyond 1 | +0.40 for one |
| prior other terminations | +0.12 each, flat beyond 3 | |
| maternal age | hinges: under 20 (+0.03/yr), over 32 (+0.035/yr), extra over 38 (+0.03/yr) | age 42 ≈ +0.47 |
| BMI | hinges: under 20 (+0.05/unit), over 25 (+0.015/unit), extra over 35 (+0.015/unit) | BMI 45 ≈ +0.43 |
| parity | first birth +0.15; above 3 prior live births +0.08 each | |
| missing BMI | +0.15 (other missing flags +0.10; they are almost never set) | |

The hidden layer has H = 10 ReLU units. Each unit is one hinge from the table: one knot on one feature.

## Why I expect it to work
Babies who need more than six hours of ventilation are mostly preterm, or born to mothers with metabolic or
vascular disease. Pregestational diabetes and chronic hypertension are the strongest antepartum risk factors for
preterm birth (spontaneous or medically indicated) and for neonatal respiratory distress. Diabetes also delays
lung maturation. These two get the largest weights.

The other weights follow the well-known risk patterns:
- **Age:** risk is U-shaped.
- **BMI:** risk rises with obesity, especially severe obesity, and also with underweight.
- **Obstetric history:** prior losses raise the risk of a preterm birth. A first birth and grand multiparity
  each carry a small extra risk.

All weights are modest and fixed by these clinical rules rather than tuned to one year's data, and the ranking
depends only on stable biological relationships. That is why I expect it to hold in 2024.

## Limits
None of these numbers was checked against data. They come from what is known about perinatal risk, so the
real AUROC is unknown. These inputs are a weak signal, because the main drivers (gestational age at delivery,
plurality, birthweight) are excluded by design. I expect an AUROC of only about 0.58–0.63.

`probe.py` is a helper I wrote to print the score for a few made-up patient profiles. It is not part of the model.
