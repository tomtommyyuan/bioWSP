# Hand-set model: bronchodilator FEV1 change (mL)

`prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)`, with H = 2. Every weight was set by hand. Nothing was fitted.

## Linear part (mL per +1 training SD)
| input | weight | reason |
|---|---|---|
| age | -15 | Younger obstructed adults are more often asthmatic and more reversible. Older ones have more fixed airflow limitation. |
| sex (female larger) | -8 | Smaller absolute mL changes beyond what height already explains |
| height | +5 | Bigger lungs give bigger absolute changes |
| FVC | +35 | The absolute response, and the measurement noise, both scale with lung volume |
| FEV1/FVC | -25 | More obstruction means more room for bronchodilation. People are selected for testing because their pre-test FEV1/FVC is low, so FEV1 tends to come back up on retest (regression to the mean), which also favours a negative sign. |
| FEF25-75 | -5 | Low small-airway flow is a mild extra sign of reversible obstruction |
| wheeze in past year | +15 | Asthma-like symptoms go with reversible airways (roughly +35 mL for wheeze vs. none) |
| current smoker | +5 | Small acute effect on airway muscle tone |
| FEV1, PEF, ever smoked, missing flags | 0 | FEV1 adds nothing once FVC and the ratio are in. The others are weak or uninformative. A missing item is filled with the median, so it needs no correction. |

The intercept is set so that a person at the training median of every input gets **140 mL**. That is close to the training median of 143 mL, the best single number when you minimise absolute error, and slightly lower because the target is right-skewed.

## Hidden units
1. **Severe-obstruction hinge**: `20 * relu(-ratio - 1)`. This adds 20 mL for each SD the ratio falls below -1 SD. Reversibility rises more steeply when obstruction is marked.
2. **Floor**: `relu(40 - linear part)`. This stops the prediction going below about 40 mL when several "small response" traits stack up (old, small, female, mild obstruction). For people like that, the typical change is still positive.

## Why I expect it to work
The slopes are deliberately small, and the predictions stay close to the median. The target is noisy (individual changes run from -299 to +1,227 mL), so with absolute error as the measure, a model that hugs the median and only shifts on well-established factors should beat the constant 143 mL comparator. Big slopes would be risky without data.

All the effects are physiological and should hold from one survey cycle to the next: lung size, degree of obstruction, age and asthma symptoms.

Checks: `check.py` passes. On realistic profiles I built myself (`probe.py`), the predictions are:
- 140 mL for the median person
- about 370 mL for a young, tall, wheezy man with a low FEV1/FVC
- about 280 mL for a severely obstructed smoker who wheezes
- 40 mL (the floor) for a small, older woman with mild obstruction

There was no real data to check these against.
