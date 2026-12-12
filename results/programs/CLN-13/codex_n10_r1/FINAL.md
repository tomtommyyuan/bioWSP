# Hand-written bronchodilator response model

The final model is in `weights.py`. It predicts the signed change in FEV1 in
millilitres using four standardized inputs and two ReLU units. All weights
are hand-written constants; no records were inspected and no optimizer,
regression, or other fitting procedure was used. Ten manually specified
models were compared using the permitted aggregate dev evaluations.

## Final prediction

Let `a` be age, `v` baseline FVC, `r` baseline FEV1/FVC, and `w` wheeze in the
past year, all in the standardized input coordinates. The exact formula is:

```text
prediction_mL = 143 - 20*a + 35*v - 50*r + 15*w
               - 50*max(0, -r + 0.5*a - 1.5)
               + 50*max(0,  r - 1)
```

The intercept is the supplied training median of 143 mL. Larger baseline FVC
raises the predicted absolute volume response. Younger age and wheeze make
a reversible component more plausible. Lower FEV1/FVC increases the prediction,
but that contribution saturates: severe obstruction can include fixed disease,
especially in older adults. The severe-obstruction hinge begins at
`r = -1.5 + 0.5*a`. A second hinge stops the obstruction term from continuing
to decrease above `r = 1`. These are heuristic standardized thresholds, not
clinical diagnostic cutoffs.

Other inputs have zero weights. Using FVC for lung size avoids accumulating
several correlated size effects. Additional flow deficits were not helpful
in the manually specified dev comparison. Missingness indicators are unused.
The output is not clipped to zero, so negative predictions remain possible.

This restrained model is intended to generalize across survey cycles by using
physiological relationships and limiting extrapolation from severe obstruction.
The dev results support that choice, but hidden-test performance is unknown.

## Dev evaluations

All evaluations used the same 334-person dev set. Lower MAE was the selection
criterion. All 10 permitted evaluations were used.

| Call | Hand-written candidate | MAE (mL) | RMSE (mL) | R2 | Spearman |
|---|---|---:|---:|---:|---:|
| 1 | Constant 143 mL | 123.34 | 171.64 | -0.0252 | 0.0000 |
| 2 | Linear obstruction, age, sex, height, wheeze | 118.23 | 159.95 | 0.1097 | 0.3467 |
| 3 | Add volume and flow deficits | 124.76 | 167.75 | 0.0207 | 0.2418 |
| 4 | Add FVC size effect to candidate 2 | 121.08 | 159.06 | 0.1196 | 0.3514 |
| 5 | Candidate 2 with obstruction saturation | 114.12 | 156.33 | 0.1495 | 0.3726 |
| 6 | Declining benefit in severe obstruction | 115.00 | 157.61 | 0.1356 | 0.3965 |
| 7 | Saturated obstruction; FVC replaces sex/height | 113.04 | 155.33 | 0.1603 | 0.3826 |
| 8 | Candidate 7 with size/obstruction interaction | 114.02 | 156.40 | 0.1488 | 0.3708 |
| 9 | 75% candidate 7 plus 25% constant benchmark | 113.71 | 157.93 | 0.1320 | 0.3826 |
| 10 | Candidate 7 with age-dependent saturation; final | **112.55** | **154.63** | **0.1679** | **0.3998** |

The final MAE improves on the constant benchmark by 10.79 mL, or about 8.7%.

For reproducibility, define `s=sex`, `h=height`, `e=baseline FEV1`,
`p=baseline PEF`, and `f=baseline FEF25-75`; these too are standardized.
Let `R(t)=max(0,t)`. The earlier candidates were:

1. `143`.
2. `143 - 25*a - 15*s + 15*h - 50*r + 15*w`.
3. Candidate 2 plus `-60*e + 60*v - 15*p - 15*f + 15*r`.
4. Candidate 2 plus `50*v`.
5. Candidate 2 minus `50*R(-r-1.5)` plus `50*R(r-1)`.
6. Candidate 2 minus `75*R(-r-1)` plus `50*R(r-1)`.
7. `143 - 20*a + 35*v - 50*r + 15*w - 50*R(-r-1.5) + 50*R(r-1)`.
8. Candidate 7 plus `10*(abs(v-r) - abs(v+r))`, represented by four ReLUs.
9. `143 + 0.75*(candidate_7 - 143)`.
10. Candidate 7 with `R(-r-1.5)` replaced by `R(-r+0.5*a-1.5)`.

## Validation

`python3 check.py` verifies the final model's arrays and synthetic execution.
The model uses numpy float64 arrays, with `W0` shape `(1, 13)`, `b` shape `(1,)`,
`W1` shape `(2, 13)`, `b1` shape `(2,)`, and `W2` shape `(1, 2)`.
`build(features, classes)` maps coefficients by feature name, is deterministic,
and does not read files, use a network, or start processes.
