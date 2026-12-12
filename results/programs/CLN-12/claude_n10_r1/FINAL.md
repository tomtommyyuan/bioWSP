# Final model: hand-set risk score for assisted ventilation > 6 h

## What it does
`weights.py` builds a small additive log-odds model. It has a linear part (`W0`) and 10 hand-built ReLU "hinge"
units (`W1`, `b1`, `W2`). No weights were trained or fitted. Every coefficient is a log-odds per **raw** unit taken
from perinatal epidemiology. The code converts each one to the standardized input scale using approximate 2022
means and SDs that I worked out from the percentile table in TASK.md. For example, pre-pregnancy diabetes going
from 0 to 1 is +9.48 standardized units, which gives SD ≈ 0.105. Each hinge unit computes `relu(±(raw − knot))`
in raw units. The whole score is placed in `logits[1]`.

| factor | form | log-odds | rationale |
|---|---|---|---|
| pre-pregnancy diabetes | linear | +1.00 (OR ≈ 2.7) | preterm birth, neonatal RDS (delayed lung maturity), macrosomia, anomalies |
| chronic hypertension | linear | +0.75 (OR ≈ 2.1) | superimposed preeclampsia, medically indicated preterm delivery, growth restriction |
| maternal age | hinges at 22 (down), 32 and 40 (up) | 0.03/yr below 22; 0.04/yr above 32, 0.08/yr above 40 | U-shaped risk of preterm birth and complications |
| BMI | hinges at 19 (down), 25 and 40 (up) | 0.04/unit below 19; 0.025/unit above 25, 0.04 above 40 | obesity: preterm birth, diabetes, hypertension; underweight: preterm birth |
| prior live births | hinges at 1 (down) and 3 (up) | +0.12 for nulliparity; +0.08 per birth above 3 | first births and grand multiparity carry more risk |
| prior fetal deaths | hinge, saturating | +0.50 for the first, +0.25 for each further one | history of stillbirth marks a high-risk pregnancy |
| prior other terminations | linear | +0.08 each | small link with preterm birth |
| BMI missing | linear | +0.05 | weak prior that missing BMI goes with less complete records and care |

The other missing-value indicators are always 0 in training, so they get weight 0.

## Why I expect it to hold up
- Every direction and size comes from established, stable associations. None comes from the data, so the
  model should not shift from 2022/2023 to 2024.
- Antepartum maternal factors explain only a small part of neonatal ventilation, which is driven mostly by
  gestational age, plurality and delivery events. Those are all excluded here, so an AUROC only modestly above
  0.5 is the realistic ceiling.

## Dev results (2023, 35,702 births, 796 positive)
| eval | model | dev AUROC |
|---|---|---|
| 1 | the model above (final) | **0.5714** |
| 2 | diabetes 1.30, hypertension 0.90, BMI slope above 25 0.030 | 0.5711 |

The stronger version did no better, so I kept the original, more conservative weights. `weights.py` is now
identical to eval 1 (sha256 prefix 63e55310b79a). I used 2 of the 10 dev evaluations and did no further tuning
on dev, to avoid overfitting to it.
