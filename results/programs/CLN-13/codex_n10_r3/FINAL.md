# Final bronchodilator-response model

The final, standalone `weights.py` contains the hand-written linear
`volume_deficit` model. Its dev MAE was **111.37 mL**, compared with **123.34 mL**
for the supplied 143 mL constant baseline: an improvement of 11.97 mL, or 9.7%.
The final file's checker-reported SHA-256 prefix, `b3f7d792db21`, matches the
file scored in evaluation 3.

`build(features, classes)` returns deterministic NumPy float64 arrays, with
`W0` shape `(1, 13)` and `b` shape `(1,)`. There is no hidden layer. In the
feature order specified by the task:

```text
W0 = [[-40, -8, 5, -160, 160, 0, -5, 0, -5, 0, 15, 3.65, 0]]
b  = [160]
prediction_ml = W0 @ x + b
```

The implementation looks up inputs by feature name. All coefficients act on
the supplied standardized measurements or unscaled missingness indicators;
the output is directly in millilitres. Predictions are signed and are not
clipped or converted into response categories.

The main signal is the contrast between separately standardized FVC and
FEV1. Preserved FVC with relatively low FEV1 suggests obstructed expiratory
flow and room for bronchodilator improvement. This contrast is a proxy, not
the raw difference between the two volumes. A common reduction in both
standardized volumes cancels in this term, reducing the tendency to confuse
small lungs with reversible obstruction.

The negative age coefficient represents a prior that older adults are more
likely to have fixed obstruction. Sex and height have small additional
effects on absolute response size. Wheeze modestly increases expected
reversibility; low mid-expiratory flow adds a small contribution. Smoking
history has only a weak negative effect. The missing-history coefficient
is `-(-5) * 0.73 = 3.65`, cancelling the contribution of the supplied
standardized imputation median. The ratio, peak flow, and current-smoking
inputs receive zero weight to avoid adding more overlapping or indirect
signals. The 160 mL intercept provides a modest central response near the
task's stated median after typical covariate contributions.

These are qualitative physiological priors with hand-chosen magnitudes,
not fitted coefficients or established causal effects. No training,
regression, optimization, or access to individual train/dev/test records
was used. Aggregate dev scores selected among the hand-written alternatives
recorded in `candidate_models.py`.

All 10 scored dev evaluations used the same 334 people:

| Evaluation | Hand-written model | MAE (mL) | RMSE (mL) | R2 | Spearman |
|---|---|---:|---:|---:|---:|
| 1 | Constant 143 mL | 123.34 | 171.64 | -0.0252 | 0.0000 |
| 2 | Balanced physiology | 116.34 | 157.88 | 0.1325 | 0.3418 |
| 3 | **Volume deficit — final** | **111.37** | **151.43** | **0.2020** | **0.4302** |
| 4 | Ratio emphasis | 123.74 | 165.12 | 0.0512 | 0.3095 |
| 5 | Small-airway flow emphasis | 116.43 | 158.01 | 0.1311 | 0.2979 |
| 6 | Body-size deficit | 120.05 | 158.15 | 0.1295 | 0.3638 |
| 7 | Saturating reversible reserve | 112.96 | 154.04 | 0.1742 | 0.4274 |
| 8 | Stronger volume deficit | 114.16 | 154.06 | 0.1740 | 0.3983 |
| 9 | Age-dependent reserve | 111.55 | 150.63 | 0.2104 | 0.3999 |
| 10 | Core volume model | 113.93 | 154.40 | 0.1703 | 0.4040 |

Evaluation 9 had a slightly better RMSE, but evaluation 3 had the lowest
MAE, the stated objective. One additional attempt failed before scoring
because the build sandbox could not import an auxiliary local module;
the evaluator explicitly reported it as not counted. All subsequently
scored models, including the final model, were self-contained.

Final verification passed `python3 check.py` and
`python3 run.py verify_model.py`. The latter uses only constructed inputs
to check deterministic finite weights, feature-order invariance, expected
physiological directions, and neutral handling of missing smoking history.

The later-cycle dev improvement supports the model's usefulness, but does
not establish its hidden-test performance. The dev MAE remains substantial,
and the difference between the two leading candidates is small. No hidden
test evaluation was available.
