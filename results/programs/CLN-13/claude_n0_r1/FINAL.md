# Final model: a linear predictor of the post-bronchodilator FEV1 change (mL), centred on the median

`prediction = W0 @ x + b` (no hidden layer). Each weight is in mL per +1 training SD of the input and was set
by hand from published knowledge about bronchodilator reversibility. Nothing was fitted.

| input | mL / SD | reason |
|---|---|---|
| baseline FEV1/FVC | -22 | more obstruction gives more reversible airway narrowing; this is the main driver |
| baseline FVC | +14 | bigger lungs give a bigger change in absolute mL |
| age | -12 | the absolute response gets smaller with age |
| wheeze past year | +14 | an asthma-like phenotype responds more (about +33 mL for wheeze yes vs no) |
| FEF25-75 | -6 | low mid-flows point to small-airway obstruction that may reverse |
| height / sex (female) | +6 / -6 | small extra adjustments for lung size |
| current smoker | +4 | a small acute response from airway tone |
| FEV1, PEF, ever-smoker, missingness flags | 0 | mostly redundant with the inputs above, so left out |

The intercept is chosen so that someone at the training median of every input gets a prediction of 140 mL,
close to the training median change of 143 mL. Centring on the median matters because the goal is mean
absolute error and the target is skewed to the right.

## Why I expect it to beat the constant 143 mL
- The model is the constant predictor plus a few small, well-known adjustments.
- The weights are kept small on purpose because the measured change is noisy. Even at the 1st and 99th
  percentiles the predictions only move about ±100 mL, so they cannot drift far from the median.
- The relationships used (obstruction, lung size, age and wheeze against absolute reversibility) are stable
  physiology, so they should still hold in the later 2011–2012 survey cycle.

## Checks
`python3 check.py` passed. On the checker's random synthetic inputs, predictions ranged from 76 to 262 mL.
There is no feedback on real data, so I can't say how well the model will actually score.
