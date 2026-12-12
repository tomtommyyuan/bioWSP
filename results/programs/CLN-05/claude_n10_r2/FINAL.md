# Final model: hand-set linear logistic score for ever-reported CHD / heart attack

## What the model does
`weights.py` builds a linear model (no hidden layer). The `no_chd_or_mi` logit is fixed at 0. The `chd_or_mi`
logit is `-7.5 + sum_k w_k * x_k`, so the score is a hand-written log-odds of having label 1. Weights (log-odds
per unit of each feature's coding):

| feature | weight | reasoning |
|---|---|---|
| Age (13 groups) | +0.255 per group | Strongest driver; CHD prevalence goes from <1% in young adults to ~25% at 80+ (≈3.3 log-odds across the range) |
| Sex (male) | +0.75 | Men have about twice the adjusted odds |
| Stroke | +0.90 | Shared atherosclerotic disease |
| HighChol | +0.65 | Causal risk factor, and people with CHD are almost always diagnosed or treated |
| HighBP | +0.55 | Causal risk factor |
| GenHlth (1–5) | +0.50 per level | People with CHD rate their health much worse |
| CholCheck | +0.50 | People with CHD are nearly always screened |
| Diabetes | +0.35 | Independent CHD risk factor (partly overlaps with BP and cholesterol) |
| Smoker (ever) | +0.35 | Causal risk factor |
| DiffWalk | +0.30 | Marker of functional limitation |
| NoDocbcCost | +0.25 | Marker of socioeconomic disadvantage |
| HvyAlcoholConsump | −0.25 | Heavy drinkers report less CHD (sick-quitters, survivor effect) |
| Income (1–8) / Education (1–6) | −0.05 / −0.03 per level | Socioeconomic gradient |
| PhysHlth, MentHlth (days) | +0.004 / +0.002 per day | Small residual effects |
| AnyHealthcare, PhysActivity, BMI | +0.05, −0.03, −0.004 | Little independent effect once the above are known |
| Fruits, Veggies | 0 | No useful independent signal expected |

## Why I expect it to work
This is a mutually adjusted, logistic-regression-style risk score with signs and sizes taken from the
cardiovascular epidemiology of self-reported survey data. Only the ranking of respondents matters for AUROC, and
that ranking depends mostly on a few dominant terms: age, sex, high BP, high cholesterol, stroke, self-rated
health, diabetes and smoking. The dev results show the AUROC hardly changes when single weights move: age slope
0.24–0.27, GenHlth 0.48–0.55 and DiffWalk 0.28–0.35 all scored 0.8388–0.8390. That flatness suggests the model
is near the best a linear model can do, and that the test-set result should match the dev result.

The intercept only sets the threshold for accuracy, sensitivity and specificity. I chose it so that about 3%
of respondents are predicted positive. That is a conservative threshold: accuracy is high, sensitivity is low.

## Dev results (9 of 10 evaluations used)
| # | change | AUROC |
|---|---|---|
| 1 | linear baseline (Age 0.27, GenHlth 0.48, DiffWalk 0.28, Sex 0.75) | 0.8389 |
| 2 | + concave age (0.34, minus 0.12 per group after group 7) + male excess shrinking after age group 8 (hidden ReLU units) | 0.8364 |
| 3 | linear, Age 0.31 | 0.8383 |
| 4 | Age 0.27, Sex 0.85 with male excess shrinking 0.08 per group after group 8 (ReLU unit) | 0.8374 |
| 5 | same as 1 with a different intercept (an Age edit failed, so this used one evaluation for nothing) | 0.8389 |
| 6 | linear, Age 0.24 | 0.8389 |
| 7 | Age 0.255, GenHlth 0.55, DiffWalk 0.35 | 0.8388 |
| 8 | GenHlth 0.50, DiffWalk 0.30, Sex 0.90 | 0.8386 |
| 9 | **final**: as 8 but Sex 0.75 | **0.8390** |

Final dev scores: AUROC 0.8390, accuracy 0.9064, sensitivity 0.155, specificity 0.984, predicted positive 2.9%
(40,218 respondents).

The hidden units I tried did not help on this data. Age was better as a straight line, and shrinking the male
excess at older ages made the score worse. So I kept the linear model.
