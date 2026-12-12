# Hand-set CHD / MI risk model

## What it is
A logistic-style score: `score = logit P(chd_or_mi)`, built mostly from a linear layer whose weights are
approximate adjusted log-odds ratios from cardiovascular epidemiology, plus 3 ReLU units for known non-linearities.
Nothing was fitted; all numbers are written as constants in `weights.py`.

Main weights (log-odds per unit):
- Age +0.24 per 5-year category (prevalence rises ~log-linearly from <1% at 18-24 to ~25% at 80+)
- Sex (male) +0.55, plus a hidden unit `0.04 * relu(13 - Age)` for men only, so the male excess is larger
  in middle age (OR ~2.2 at 50-54) than in the oldest group (OR ~1.7)
- GenHlth +0.45 per level, Stroke +0.90, HighChol +0.60, HighBP +0.55, CholCheck +0.50, Diabetes +0.35,
  Smoker +0.35, DiffWalk +0.30, NoDocbcCost +0.25, AnyHealthcare +0.10
- PhysHlth +0.008/day, MentHlth +0.003/day, Income -0.07/level, Education -0.04/level, PhysActivity -0.05
- HvyAlcoholConsump -0.25 (in cross-sectional surveys, people with heart disease often stop drinking heavily)
- Fruits, Veggies 0; BMI has no linear term (its effect mostly runs through BP, diabetes and cholesterol).
  Two small hidden units add risk for low BMI (`0.04 * relu(22 - BMI)`, frailty or weight loss from illness)
  and severe obesity (`0.01 * relu(BMI - 35)`)
- Intercept -6.9. This puts a mean-profile respondent at about 6% and the population average near the 9.3% base rate.

## Why I expect it to work
This is a cross-sectional survey, so prevalent CHD is driven mainly by age, sex and general health. It is also
strongly tied to diagnosed comorbidities: hypertension, high cholesterol (which is often treated after a cardiac
event), diabetes and stroke. The weights give these the most influence, and they are shrunk to adjusted
sizes because the risk factors are correlated. The signs are standard, and the sizes are in line with
published logistic models on BRFSS-derived "health indicators" data, which reach AUROC of about 0.83–0.85. Only
ranking matters, so moderate errors in individual weight sizes cost little AUROC. I expect about 0.82–0.84.

The threshold is score > 0, meaning predicted risk above 50%. With a 9.3% base rate, only a small share of
respondents (the very high-risk ones) will be predicted positive. So specificity and accuracy will be high
and sensitivity low.
