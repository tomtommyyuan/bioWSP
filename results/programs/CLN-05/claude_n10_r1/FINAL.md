# Final model: hand-set logistic score for CHD / heart attack (BRFSS 2025)

## What it does
`weights.py` builds a **linear (logistic-style) model** with no hidden layer. Only the `chd_or_mi` logit is non-zero,
so the score is `INTERCEPT + sum(coef_f * x_f)`, which reads as the log-odds of having ever been told about
coronary heart disease or a heart attack. No number was fitted. Every weight is a log-odds value I chose from
cardiovascular epidemiology and from the size of adjusted associations usually seen in BRFSS-type survey data:

| feature | log-odds weight | reasoning |
|---|---|---|
| Age (per 5-yr group) | +0.27 | strongest single risk factor; "ever told" prevalence rises steadily with age |
| Sex (male) | +0.75 | men have roughly twice the odds |
| GenHlth (per step toward poor) | +0.45 | people who already have heart disease rate their health worse |
| Stroke | +0.90 | shares atherosclerosis with CHD |
| HighChol | +0.60 | causal risk factor, and diagnosed together with CHD |
| HighBP | +0.55 | causal risk factor |
| CholCheck | +0.50 | contact with health care makes a diagnosis more likely |
| Diabetes | +0.40 | raises CHD risk about 2x (part of that is already carried by BP and cholesterol) |
| Smoker | +0.35 | causal risk factor |
| DiffWalk | +0.30 | frailty and angina limit walking |
| NoDocbcCost | +0.25 | marker of social disadvantage |
| AnyHealthcare | +0.10 | access leads to diagnosis |
| PhysHlth / MentHlth (per day) | +0.006 / +0.003 | marks illness burden |
| Income (per level) / Education (per level) | -0.06 / -0.03 | socioeconomic gradient |
| HvyAlcoholConsump | -0.30 | heavy drinkers report less CHD (sick people quit drinking, plus selection) |
| PhysActivity / Veggies / BMI | -0.05 / -0.02 / -0.005 | small effect once BP, cholesterol and diabetes are in the model |
| Fruits | 0 | no independent effect expected |

The intercept is -7.4. It only affects the score > 0 cut-off (accuracy and sensitivity), not AUROC. With it, a
healthy 60-64-year-old woman comes out at about 1-1.5% and an 80+ man with high BP, high cholesterol, diabetes and
fair health at about 40%.

## Why I expect it to work
AUROC depends only on how respondents are ranked. The main drivers of the ranking here are age, sex, self-rated
health, earlier stroke, and the diagnosed risk factors (BP, cholesterol, diabetes, smoking). Their directions and
rough sizes are well established. A logistic model with sensible log-odds is typically close to the best you can
get from these 21 coarse survey answers; trained models on the equivalent BRFSS 2015 data reach about 0.84-0.85.

## Dev results (2 of 10 evaluations used)
1. **This linear model (final, sha256 d8cc26bf95b9):** AUROC **0.8389**, accuracy 0.9057, sensitivity 0.159,
   specificity 0.983, predicted positive 3.1%.
2. The same model plus two ReLU units: the age slope flattening after 65-69, and the male excess shrinking after
   55-59. AUROC 0.8369, slightly worse. This fits the outcome being cumulative ("ever told"), where prevalence
   keeps climbing with age. I removed the units and went back to model 1.

I stopped there so that I would not tune the weights to the dev set through repeated evaluations.
