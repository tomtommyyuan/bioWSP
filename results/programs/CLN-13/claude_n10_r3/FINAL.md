# Final model: hand-set linear predictor of bronchodilator FEV1 change (mL)

`weights.py` holds a linear model (no hidden layer): `prediction = W0 @ x + b`. All weights were set by hand
from what is known about airway reversibility. Nothing was fitted.

| input (per training SD) | weight (mL) | reason |
|---|---|---|
| intercept | 140 | slightly below the 143 mL training median, since MAE rewards medians and the target is right-skewed |
| baseline_fvc_ml | +30 | the absolute mL response grows with lung size and the volume that can be recruited |
| baseline_fev1_fvc | -22 | more obstruction (a lower ratio) means more reversible airflow limitation |
| wheeze_past_year | +15 | asthma-like symptoms go with greater reversibility |
| age_years | -12 | older airways (fixed, emphysematous obstruction) respond less in absolute terms |
| sex_code | -8 | women have a smaller mL response, partly through size |
| baseline_fef25_75_ml_s | -5 | low small-airway flow goes with more reversibility |
| current_smoker | +4 | a small extra reversible (inflammatory) component |
| others | 0 | height is already captured by FVC; FEV1 and PEF are collinear with FVC and the ratio; the missingness flags carry no clear signal |

**Why I expect it to hold in 2011-2012:** the coefficients are small, their signs come from physiology, and
none were tuned to a particular cycle. The prediction stays close to the median, which keeps MAE safe on a
skewed target with outliers.

## Dev results (2009-2010, 334 people), all 4 evaluations used
| # | model | MAE | RMSE | R2 | Spearman |
|---|---|---|---|---|---|
| 1 | **this linear model (final)** | **115.75** | 159.41 | 0.116 | 0.351 |
| 2 | constant 143 mL (comparator) | 123.34 | 171.64 | -0.025 | 0.000 |
| 3 | same coefficients ×1.6, intercept 143 | 116.91 | 157.21 | 0.140 | 0.351 |
| 4 | ratio -12 plus a ReLU unit for obstruction beyond -0.5 SD, intercept 136 | 116.49 | 159.75 | 0.112 | 0.359 |

The final model beats the constant comparator by about 7.6 mL MAE on dev. Variants 3 and 4 were within about
1 mL of it, which is within noise, so I kept the simplest, first-specified model and did not tune further
against dev. The final file has the same weights as evaluation 1. Its hash changed (afc4c23eeb94 vs
0e6b241a8fd1) only because I edited comments and how the dict is indexed.
