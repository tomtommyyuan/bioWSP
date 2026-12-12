# Final model

A hand-set **linear** model (no hidden layer). Only the malignant logit is nonzero, so
score = sum over 8 inputs of `weight * (x - centre) / spread`.

| feature | centre | spread | weight | rationale |
|---|---|---|---|---|
| radius_worst | 17.2 | 4.5 | 1.4 | malignant nuclei are larger; the largest nuclei separate best |
| concave_points_worst | 0.128 | 0.065 | 1.5 | indented, irregular contours are the strongest shape cue |
| texture_worst | 26.4 | 6.0 | 0.9 | coarser, more uneven chromatin |
| smoothness_worst | 0.135 | 0.023 | 0.5 | local irregularity of the outline |
| concave_points_mean | 0.057 | 0.039 | 0.5 | concavity across all nuclei, not just the largest |
| symmetry_worst | 0.295 | 0.06 | 0.3 | asymmetric nuclei |
| radius_se | 0.45 | 0.28 | 0.5 | pleomorphism: variation in nuclear size |
| texture_mean | 19.7 | 4.3 | 0.3 | texture over all nuclei |

The centres are roughly the midpoint between typical benign and malignant values, and the spreads are
typical within-class spreads. I took both from what I already knew about this kind of cytology data,
cross-checked against the percentile table in TASK.md. Nothing was fitted. Dividing by the spread puts every
feature on a comparable scale, so the weights act as relative importances. The heaviest weights go to
size, concavity and texture, the three cues known to carry most of the signal. I left out redundant size
measures (perimeter and area), because they are almost collinear with radius.

I expect the model to generalise because it is linear, has few parameters and uses monotone, well-known
cues, so it has little room to overfit the dev set.

## Dev results (1 of 10 allowed evaluations used)
AUROC 0.9986, accuracy 0.9910, sensitivity 0.976, specificity 1.000, predicted malignant 36.0% (111 records).

I made no further changes after this evaluation, to avoid tuning to the dev set.
