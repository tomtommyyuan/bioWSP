# Hand-written model: CAP >= 274 dB/m (hepatic steatosis) from routine labs and body measures

## What the model does
The score is a hand-set logistic-style risk score in the spirit of the Fatty Liver Index (FLI) and the Hepatic
Steatosis Index. FLI is built from waist, BMI, ln(triglycerides) and ln(GGT). This score adds the liver enzyme pattern,
blood sugar markers, sex and age. Nothing was fitted. Every coefficient is a literature-informed constant.

The linear part (`W0`), per unit:
- Body fat: waist +0.075/cm, BMI +0.06/(kg/m²), height −0.02/cm (acts as a waist-to-height ratio), hip
  −0.015/cm (acts as a waist-to-hip ratio; hip fat goes with less liver fat).
- Blood sugar: told diabetes +0.45, borderline +0.30, HbA1c +0.30 per % (capped at 9 %), fasting glucose +0.002 per
  mg/dL (capped at 250). Where fasting glucose was not measured, the fill value is 95, which is near neutral.
- Sex and age: male +0.35, age +0.018/yr up to 60, then slightly falling.
- Other: uric acid +0.10 per mg/dL, WBC +0.03 (capped at 12), cholesterol +0.002, platelets +0.001.

Hidden ReLU layer (H = 40): each unit is `relu(x_j − knot)`. Together the units build piecewise-linear logarithms,
held flat beyond the outer knots:
- 0.75·ln(TG), clipped to 40–800 mg/dL
- 0.85·ln(ALT), clipped to 8–150 U/L
- −0.45·ln(AST), clipped to 11–150 U/L. With the ALT term this rewards an ALT/AST ratio above 1, which is typical of
  fatty liver; a high AST relative to ALT points more to alcohol or other liver disease.
- 0.30·ln(GGT), clipped to 8–300 IU/L
- 0.50·ln(serum glucose), clipped to 75–300 mg/dL
- The caps on HbA1c, fasting glucose, age and WBC

Taking logs and clipping keeps extreme enzyme values (for example acute hepatitis) from dominating the ranking.

The intercept is set inside `build()` by a fixed rule: a participant with the median values from TASK.md scores
logit(1912/4828) − 0.1. This affects only the score > 0 threshold, not the AUROC.

## Why I expect it to work
CAP is driven mainly by central obesity and insulin resistance: waist, BMI, triglycerides, ALT, high blood sugar and
diabetes. FLI-type scores built on these inputs reach an AUROC of about 0.80–0.85 against ultrasound or CAP in NHANES
cohorts. Using log enzymes and triglycerides follows those published indices.

## Dev results (1,610 participants, 604 positive)
| version | AUROC | accuracy | sensitivity | specificity | predicted positive |
|---|---|---|---|---|---|
| v1 (waist 0.060, BMI 0.050) | 0.8540 | 0.7571 | 0.803 | 0.730 | 47.0% |
| **final** (waist 0.075, BMI 0.060) | **0.8553** | 0.7571 | 0.810 | 0.726 | 47.5% |

Only these two dev evaluations were used, so there was little tuning on the dev set. The change between them was
chosen beforehand because body fat measures are known to be the strongest predictors of CAP. The 0.001 gain is within
noise.

`probe.py` is a sanity-check script. It prints the model's score for hand-made example participants and does no
fitting.
