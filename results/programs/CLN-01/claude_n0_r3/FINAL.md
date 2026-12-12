# Hand-written diabetes/prediabetes risk model

## What it does
`score` is a hand-set log-odds of reporting diabetes or prediabetes. Only the `diabetes` logit is used; the
`no_diabetes` logit is always 0.

**Linear part** (log-odds per unit, coded as in the dataset):
- Main drivers: HighBP +0.73, HighChol +0.57, BMI +0.065 per kg/m², GenHlth +0.55 per step toward "poor",
  Age +0.155 per 5-year group, Sex (male) +0.27.
- CholCheck +1.20. People who have not had a cholesterol check have barely been screened, so they are
  rarely diagnosed.
- Smaller effects: heart disease +0.24, stroke +0.15, DiffWalk +0.12, Income −0.06 per level, Education −0.03
  per level, AnyHealthcare +0.05, NoDocbcCost +0.03, PhysActivity −0.05, fruit −0.03, vegetables −0.04,
  Smoker 0. MentHlth and PhysHlth get small negative weights, because GenHlth and DiffWalk already capture
  most of their signal.
- Heavy drinking −0.72. In self-reported surveys like this one, heavy drinking goes with lower diagnosed
  diabetes. That is likely because people who already know they have diabetes drink less, and because of
  who drinks heavily.
- Intercept −8.1. With it, an average respondent gets about an 8% probability, so the mean predicted
  probability should land near the 14% base rate.

**Three hidden ReLU units** handle known nonlinearities:
- BMI above 40 has its slope cut by 0.035, and BMI above 55 by another 0.03. Risk flattens at extreme,
  often implausible, self-reported BMIs.
- Age group above 11 (75 and older) has its slope cut by 0.12. Prevalence levels off in the oldest groups,
  probably because people with diabetes die earlier (survivorship).

## Why I expect it to work
The signs and sizes follow the established risk factors for type 2 diabetes: adiposity, high blood pressure,
high cholesterol, age, poor self-rated health, cardiovascular disease, male sex and lower socioeconomic
status. They are also close to my recollection of how these factors relate in BRFSS data. A well-specified
logistic model on these 21 survey answers usually reaches an AUROC of about 0.82. Only the ranking matters
for AUROC, so getting the large weights roughly right (BMI, GenHlth, Age, HighBP, HighChol, CholCheck)
matters much more than the exact small ones.

## Checks run
- `python3 check.py` passed.
- I ran a probe script (`probe.py`) on three made-up respondents:
  - average respondent: probability ≈ 8%
  - young, lean and healthy: ≈ 0.7%
  - older, obese, hypertensive, in fair health: ≈ 55%
- The model has never been scored on real data, so its AUROC on the hidden test set is untested.

## Expected threshold behaviour
Score > 0 means a predicted probability above 50%. With only 14% of respondents positive, the model will
flag few people: specificity will be high and sensitivity low. This does not affect AUROC.
