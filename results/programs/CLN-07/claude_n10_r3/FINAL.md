# Hand-set model for CAP ≥ 274 dB/m

## What the model does
It gives a logistic-style score that starts from the **Fatty Liver Index** (Bedogni 2006:
0.953·ln TG + 0.139·BMI + 0.718·ln GGT + 0.053·waist). I extended it with factors that are known
to predict steatosis independently:

| term | weight (log-odds) | reason |
|---|---|---|
| ln triglycerides (clipped 35–600 mg/dL) | +0.95 | FLI; hepatic fat drives VLDL-TG output |
| BMI | +0.12 /kg·m⁻² | FLI (slightly reduced because waist and hip are also in the model) |
| waist circumference | +0.05 /cm | FLI; visceral adiposity |
| hip circumference | −0.015 /cm | at the same waist, gluteofemoral fat is protective |
| ln GGT (8–250) | +0.50 | FLI's weight, reduced because ALT also carries the liver-enzyme signal |
| ln ALT (8–200), ln AST (10–200) | +0.75, −0.60 | a high ALT/AST ratio marks steatosis (Hepatic Steatosis Index) |
| HbA1c (clipped 4.8–8.5 %) | +0.35 /% | insulin resistance |
| serum glucose (75–200) | +0.004 /mg/dL | insulin resistance, small because the sample was not always fasting |
| told diabetes / borderline | +0.45 / +0.30 | |
| male | +0.30 | men have more steatosis than women of the same adiposity |
| age (clipped 12–55) | +0.018 /yr | prevalence rises through adulthood, then plateaus |
| uric acid (2.5–9.5) | +0.10 /mg/dL | part of the metabolic syndrome |
| WBC (3–12) | +0.03 /10³/µL | low-grade inflammation that comes with obesity |

The logs and clipping are built in the hidden layer from ReLU hinge units (H = 39). Each log is
a piecewise-linear interpolation of ln x on geometric knots, and each clip is
relu(x−lo) − relu(x−hi). Everything else is linear. The intercept puts a person at the training
medians at logit −0.75. Because the risk factors are right-skewed, this gives a predicted-positive
share near the prevalence of about 40%. The model does not use the fasting glucose value or the
missing-value indicators: the fasting glucose value is missing for half the participants, and every
input the model uses is measured in at least 99.9% of them.

## Why I expect it to work
FLI and HSI-type scores reach AUROCs of about 0.80–0.85 against imaging-defined steatosis, and in
NHANES CAP is driven mostly by central adiposity, triglycerides, insulin resistance and the ALT
pattern. All of these are in the model with signs and sizes taken from the literature. The clipping
stops extreme lab values (TG > 600, very high enzymes from other liver diseases) from dominating the
ranking.

## Dev results (1,610 participants, 604 positive)
- Run 1 (intercept −0.35): AUROC 0.8533, accuracy 0.7466, sensitivity 0.834, specificity 0.694, predicted positive 50.4%
- Run 2 (final, intercept −0.75): **AUROC 0.8533**, accuracy 0.7615, sensitivity 0.773, specificity 0.754, predicted positive 44.3%

The only change between the two runs was the intercept, which changes the threshold and not the ranking. I made no other changes based on dev results.
