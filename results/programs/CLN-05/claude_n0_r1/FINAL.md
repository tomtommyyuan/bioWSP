# Hand-written CHD / MI risk model

`weights.py` is a model that works like logistic regression. All weights are set by hand; nothing was fitted. The
score is `logits[1] - logits[0]`, and `logits[0]` is always 0, so the score is the log-odds of label 1.

## Main effects (log-odds per unit)
- **Age** +0.27 per 5-year group. This is by far the strongest predictor, since prevalence rises from under 1% in the
  young to over 20% in those 75 and older.
- **Sex (male)** +0.70, **Stroke** +0.95, **HighChol** +0.60, **HighBP** +0.55, **Diabetes** +0.40,
  **ever-smoker** +0.35. These are the classic risk factors, given adjusted odds ratios of about 1.4 to 2.5.
- **GenHlth** +0.45 per level, **DiffWalk** +0.35, **PhysHlth** +0.006/day, **MentHlth** +0.004/day. People with CHD
  report worse health and functional limits.
- **CholCheck** +0.60, **AnyHealthcare** +0.15. A diagnosis needs contact with the health system, and almost everyone
  with CHD has had their cholesterol checked.
- **Income** −0.06 per level, **Education** −0.04 per level, **NoDocbcCost** +0.25. These capture the
  socioeconomic gradient.
- **HvyAlcoholConsump** −0.30. Current heavy drinkers in surveys tend to be younger and healthier, and many people
  cut down after an MI.
- **PhysActivity** −0.05 and **BMI** +0.005/unit are kept small, because their effects mostly pass through BP,
  lipids, diabetes and general health. **Fruits** and **Veggies** are 0.

## Hidden units (3 ReLUs, set by hand)
1. `relu(7 − Age)` × −0.12: risk falls off more steeply below age 50.
2. `relu(Age − 9)` for men only (built with a large Sex weight) × −0.08: the excess risk for men shrinks at older
   ages.
3. `relu(22 − BMI)` × +0.03: a low BMI in adults often goes with frailty or illness.

## Intercept
The intercept is −7.5. It puts a typical respondent at roughly 5 to 10% risk; for example, a man aged 70–74 with high
BP and high cholesterol gets about 15%. The intercept only affects the threshold-based metrics (accuracy etc.), not
AUROC. Because it is set by hand, the share predicted positive at score > 0 will be small.

## Why it should work
Published logistic models on BRFSS heart-disease indicators (the same 21 variables) reach an AUROC of about 0.84–0.85,
driven mainly by age, general health, sex, stroke, BP, cholesterol, diabetes and smoking. This model gives those
variables the right signs and roughly the right relative sizes, which is what matters for ranking. So I expect an
AUROC in the low 0.80s, though nothing was scored before the hidden test.
