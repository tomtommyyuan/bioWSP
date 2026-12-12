# Final model: hand-set logistic score for ever-reported CHD / MI

## What it does
`weights.py` builds a **linear (logistic-style) model**. Row 0 of `W0` and `b` is zero; row 1 holds hand-chosen
log-odds coefficients, so `score = logits[1] - logits[0]` is a risk score (a log-odds) for reporting coronary heart
disease or a heart attack. There is no hidden layer. Nothing was trained or fitted; every number is written as a
constant.

| feature | log-odds weight | rationale |
|---|---|---|
| Age (per 5-yr band) | +0.25 | strongest factor; prevalence goes from about 1% at 18-24 to about 25% at 80+ |
| Sex (male) | +0.75 | men have about twice the odds of CHD |
| HighBP | +0.50 | major modifiable risk factor |
| HighChol | +0.60 | major modifiable risk factor; also reflects statin and lipid follow-up after diagnosis |
| Diabetes | +0.40 | CHD risk equivalent; partly overlaps with BP and cholesterol |
| Smoker (ever) | +0.35 | lifetime smoking; includes former smokers, so the effect is diluted |
| Stroke | +0.85 | shared atherosclerosis |
| GenHlth (per level) | +0.45 | people with heart disease rate their health worse |
| DiffWalk | +0.25 | angina, heart failure, frailty |
| PhysHlth / MentHlth (per day) | +0.006 / +0.004 | small extra signal beyond GenHlth |
| CholCheck | +0.60 | nearly everyone with CHD gets their cholesterol checked |
| AnyHealthcare | +0.15 | diagnosis requires contact with the health system |
| NoDocbcCost | +0.20 | socioeconomic disadvantage |
| HvyAlcoholConsump | -0.30 | heavy drinking is reported less by sick people, and drinking stops after diagnosis |
| PhysActivity | -0.05 | mostly already captured by GenHlth and DiffWalk |
| Income (per level) / Education (per level) | -0.06 / -0.03 | socioeconomic gradient |
| BMI, Fruits, Veggies | 0 | effects mostly mediated by BP, cholesterol and diabetes |
| intercept | -7.5 | sets about 3% predicted positive at score > 0; AUROC does not depend on it |

## Why I expect it to work
CHD prevalence in survey data is driven mostly by age, sex and the classic risk factors (blood pressure, cholesterol,
diabetes, smoking, prior stroke). Self-rated health and difficulty walking add strong signal about existing disease.
A logistic model with these signs and sizes, close to adjusted odds ratios reported in BRFSS-based studies, should
rank respondents well. The dev set has about 40,000 respondents, and this model's ranking held up across all six
variants I scored.

## Dev results (6 of 10 evaluations used)
| # | variant | AUROC |
|---|---|---|
| 1 | **linear model above (final, sha 7a317cc40a3a)** | **0.8389** (acc 0.907, sens 0.140, spec 0.986, 2.6% predicted positive) |
| 2 | + hidden units for age x {sex, HighChol, HighBP, diabetes}, risk shrinking with age | 0.8348 |
| 3 | Age weight 0.30 | 0.8385 |
| 4 | GenHlth weight 0.55 | 0.8386 |
| 5 | Sex 0.85, Stroke 1.0, Diabetes 0.45, BMI +0.005 | 0.8386 |
| 6 | age interactions with opposite sign (risk growing with age), centred at age band 10 | 0.8386 |

All the changes I tried scored the same or worse, so I kept the simple linear model from evaluation 1. Its expected
test AUROC is about 0.84. Accuracy, sensitivity and specificity depend on the intercept, which I set by guesswork:
it is conservative and flags only about 2.6% as positive, compared with a 9.3% base rate.
