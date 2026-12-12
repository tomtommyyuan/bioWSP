# Final hand-written model

`weights.py` implements `build(features, classes)` using deterministic NumPy
arrays. It returns a linear model (`W0`, `b`), with the benign logit fixed at
zero and the malignant logit equal to the following score:

| Input | Weight | Reference value |
|---|---:|---:|
| radius_worst | 0.60 | 16.5 |
| radius_mean | 0.15 | 14.5 |
| concave_points_worst | 22.0 | 0.13 |
| concave_points_mean | 12.0 | 0.06 |
| concavity_worst | 1.5 | 0.30 |
| texture_worst | 0.10 | 26.0 |
| texture_mean | 0.04 | 20.0 |
| radius_se | 2.0 | 0.45 |
| smoothness_worst | 4.0 | 0.14 |
| symmetry_worst | 1.5 | 0.30 |

The score is the sum of `weight * (input - reference)` over these terms.
Equivalently, the intercept is -21.415. All other input weights are zero.
Reference values set the classification threshold; they do not affect AUROC.

## Rationale

Malignancy commonly accompanies enlarged nuclei, irregular nuclear contours,
and heterogeneous chromatin. The score therefore emphasizes nuclear radius
and concave portions of the contour, with smaller contributions from texture
and local radius variation. The largest-three summaries emphasize conspicuous
abnormal nuclei, while the means provide additional evidence about the overall
population. Radius standard error supplies a modest heterogeneity cue, though
it also depends on the number of nuclei measured. Symmetry receives only a
small heuristic weight because its definition is underspecified.

Weights account for the supplied raw feature scales: concave-point fractions
need much larger numerical coefficients than radius. Perimeter and area are
omitted to limit repeated size evidence. Compactness is omitted, and no
coefficient assumes that concave-point values are literal counts. Standard
errors with ambiguous interpretation and fractal-dimension features are also
omitted. These are manually chosen morphology heuristics, not fitted weights
or estimated class statistics. The model reads no files and uses no processes,
network access, randomness, optimization, or training data.

## Validation and dev results

`python3 check.py` passed: `W0` has shape `(2, 30)` and 10 nonzero entries;
the synthetic-input checks completed successfully.

Only **one of the ten permitted dev evaluations** was used:

| Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted malignant |
|---|---:|---:|---:|---:|---:|
| Initial and final linear model | 1.0000 | 1.0000 | 1.000 | 1.000 | 36.9% |

The evaluation covered 111 records, including 41 malignant records. The weights
were unchanged after this result. Evaluated `weights.py` SHA-256 prefix:
`1f6c60728176`.

The dev result supports this ranking rule on the available evaluation set;
hidden-test performance remains unknown. Scores are ranking margins, not
calibrated probabilities.
