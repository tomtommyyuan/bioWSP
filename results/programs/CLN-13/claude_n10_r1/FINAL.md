# Final model: hand-set linear predictor of bronchodilator FEV1 change (mL)

## What it does
A linear model, `prediction = W0 @ x + b`, with no hidden layer. Every coefficient is in mL per
training standard deviation of the input. I set them by hand from what is known about airway reversibility:

| input | mL per SD | reason |
|---|---|---|
| age | -12 | absolute reversibility falls with age |
| sex (larger = female) | -12 | women have smaller lungs, so smaller mL changes |
| height | +6 | bigger lungs give bigger mL changes |
| baseline FVC | +22 | more volume that can be recruited (the main size term) |
| baseline FEV1/FVC | -18 | more obstruction means more reversibility |
| baseline FEF25-75 | -8 | narrower small airways at the same size mean more to reverse |
| wheeze in the past year | +12 (about +29 mL for yes vs no) | asthma-like, reversible disease |
| current smoker | +4 | slightly higher bronchomotor tone |
| FEV1, PEF, ever-smoker, missingness flags | 0 | FEV1 is already covered by FVC × ratio; the rest have little expected effect |

The intercept is set so that a person at every training median gets 140 mL, close to the training
median change of 143 mL. That suits an absolute-error goal on a right-skewed target. The coefficients are
deliberately modest because the response is noisy: repeat-test variability alone is around 100 mL.

## Why I expect it to work
In NHANES 2007-2012, the bronchodilator was given mostly to people with low pre-test FEV1/FVC, so the sample
is enriched for obstruction. In such samples, the absolute response in mL tracks lung size (FVC, sex,
height, age) and how much obstruction there is (ratio, FEF25-75, wheeze). These relationships are
physiological and should carry over to a later survey cycle.

## Dev results (2009-2010, 334 people)
| model | MAE (mL) | RMSE | R2 | Spearman |
|---|---|---|---|---|
| constant 143 mL | 123.34 | 171.64 | -0.025 | 0.00 |
| **this model (final)** | **116.19** | 160.06 | 0.109 | 0.338 |
| same signs, about 1.35× stronger coefficients | 116.64 | 158.55 | 0.125 | 0.333 |

I kept the more conservative version because it had the better MAE, which is the goal. I stopped after
3 of the 10 dev evaluations so the model would not be tuned to the dev set.
