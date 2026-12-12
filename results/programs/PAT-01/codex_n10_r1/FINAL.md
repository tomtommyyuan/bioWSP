# Final model

`weights.py` implements a hand-written linear model with eight nonzero input
weights, `W0` of shape `(2, 30)`, and `b` of shape `(2,)`. There is no hidden layer.
The benign logit is zero. The malignant logit, and therefore the ranking score,
is the sum of `strength * (measurement - anchor) / scale` over this table:

| Measurement | Anchor | Scale | Strength |
|---|---:|---:|---:|
| radius_worst | 16.0 | 4.0 | 2.2 |
| concave_points_worst | 0.120 | 0.060 | 1.4 |
| concave_points_mean | 0.055 | 0.035 | 0.4 |
| texture_worst | 26.0 | 7.0 | 0.6 |
| texture_mean | 19.5 | 5.0 | 0.3 |
| smoothness_worst | 0.140 | 0.025 | 0.5 |
| radius_se | 0.400 | 0.300 | 0.45 |
| fractal_dimension_worst | 0.085 | 0.020 | -0.35 |

All constants were chosen manually. Anchors are reference points, not class
means or fitted thresholds. The implementation resolves both features and
classes by name and uses deterministic NumPy operations without file access,
network access, subprocesses, training, or fitting.

## Rationale

Enlarged nuclei and irregular, indented nuclear contours provide the strongest
evidence in the score. Worst radius represents enlargement without repeatedly
counting its correlated perimeter and area measurements. Mean and worst
concave-point measurements represent both widespread and pronounced contour
irregularity, using the fractional scales supplied in TASK.md.

Mean and worst texture add evidence from variation in gray levels. The positive
smoothness term follows the documented meaning, local variation in radius
lengths. Radius standard error is a modest supplementary cue to size variation;
it is not treated as a direct variance estimate because the number of nuclei
also affects a standard error. A small negative fractal-dimension contribution
tempers rough-contour evidence. This is a conditional modeling assumption, not
a claim that fractal dimension alone indicates benignity.

The relative strengths keep enlargement and contour irregularity dominant while
allowing texture and local variation to distinguish lesions with similar size.
No compactness formula, concave-point count interpretation, assumed physical
unit, or image-derived feature was introduced.

## Development evaluations

Five of the ten permitted evaluations were used. Only aggregate metrics were
observed; no individual records, predictions, or labels were inspected.

| Call | Manually specified variant | AUROC | Accuracy | Sensitivity | Specificity | Predicted malignant |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial seven-input linear model | 0.9979 | 0.9910 | 0.976 | 1.000 | 36.0% |
| 2 | Share texture evidence between mean and worst | 0.9979 | 0.9910 | 0.976 | 1.000 | 36.0% |
| 3 | Increase size contribution relative to concave points; **selected** | **0.9990** | **0.9820** | **0.976** | **0.986** | **36.9%** |
| 4 | Cap three secondary contributions using three ReLU units | 0.9990 | 0.9820 | 0.976 | 0.986 | 36.9% |
| 5 | Linear model with stronger texture evidence | 0.9986 | 0.9730 | 0.976 | 0.971 | 37.8% |

For reproducibility, call 1 used the final table except that radius_worst had
strength 1.8, concave_points_worst 1.6, concave_points_mean 0.5, texture_worst
0.9, and texture_mean was absent. Call 2 changed the two texture terms to their
final values. Call 3 changed the three size/concave-point strengths to their
final values. Call 4 used call 3 with radius_se capped at 0.9, smoothness_worst
at 0.18, and fractal_dimension_worst at 0.11. Call 5 used call 3 with
texture_worst strength 0.9 and texture_mean strength 0.45. All other constants
remained as shown in the table.

The final model restores call 3's coefficients. It ties the best observed AUROC
with fewer parameters than the capped variant. Selection follows the requested
ranking objective, even though the initial variant had higher accuracy at zero.
At score > 0, the selected model has 40 true positives, 69 true negatives, one
false positive, and one false negative on the 111 dev records.

`python3 check.py` passed for the final model. The hidden test set was not
evaluated; the figures above are development results.
