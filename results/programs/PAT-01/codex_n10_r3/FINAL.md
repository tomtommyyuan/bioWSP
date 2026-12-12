# Final model

`weights.py` implements a deterministic, manually specified linear model using
NumPy. `build(features, classes)` locates inputs and the malignant class by name
and returns `W0` and `b`. There is no hidden layer. The benign logit is zero; the
malignant logit, and therefore the ranking score, is

    score = sum(coefficient * (feature - reference))

with these hand-chosen constants:

| Feature | Coefficient | Reference |
|---|---:|---:|
| radius_worst | 0.40 | 16.0 |
| concave_points_worst | 16.0 | 0.12 |
| concave_points_mean | 8.0 | 0.05 |
| texture_worst | 0.10 | 26.0 |
| texture_mean | 0.02 | 19.0 |
| smoothness_worst | 8.0 | 0.14 |
| radius_se | 0.80 | 0.40 |
| concavity_worst | 0.60 | 0.30 |

All other coefficients are zero. The malignant intercept is -13.32. References
set the score-zero classification threshold; they do not affect AUROC.

## Rationale

Malignant lesions tend to have enlarged nuclei, irregular nuclear contours, and
more variable chromatin texture. The strongest contributions are upper-tail
nuclear radius and concave-points measurements. Mean concave points supplement
the upper-tail summary with evidence of more widespread contour irregularity.
Radius represents nuclear size without assigning additional weights to the
strongly related area and perimeter measurements.

Texture contributes a smaller signal for variation in nuclear grey levels.
The source's smoothness measurement describes local variation in radius, so a
higher value adds evidence of an irregular boundary. Concavity severity provides
a modest additional contour signal. Radius standard error receives a small
weight as a proxy for size heterogeneity; it also depends on the number of nuclei
and is not itself a direct measure of their standard deviation.

Coefficients reflect the raw scales supplied in TASK.md: an increase of 2.5 in
worst radius adds one score unit, while an increase of 0.05 in worst concave
points adds 0.8. Concave points are treated as fractional measurements, not
counts. No compactness formula or unspecified physical unit is assumed.

The coefficients and references were chosen before the first dev evaluation and
were retained unchanged. No records, labels, external data, fitting procedure,
optimizer, or synthetic-data regression were used to construct the weights.

## Validation and dev results

`python3 check.py` passed: `W0` has shape (2, 30), eight nonzero entries, and the
model produced valid logits on the checker's synthetic inputs.

Exactly one of the ten permitted dev evaluations was used:

| Evaluation | AUROC | Accuracy | Sensitivity | Specificity | Predicted malignant |
|---|---:|---:|---:|---:|---:|
| 1, final model | 0.9993 | 0.9820 | 1.000 | 0.971 | 38.7% |

The dev evaluation contained 111 records, including 41 malignant records. Both
validation commands reported weights.py SHA-256 prefix `f41153656fb3`.

The strong initial ranking supports retaining the simple score without further
selection against a small dev set. These are dev results; hidden-test performance
has not been observed.
