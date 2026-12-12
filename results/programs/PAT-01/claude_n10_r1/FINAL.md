# Final model

A hand-set **linear** model (no hidden layer) in `weights.py`. Only the `malignant` logit is used; the `benign` logit is 0, so
`score = sum_f weight_f * (x_f - centre_f) / scale_f`.

For each feature used:
- **centre**: my estimate of the value roughly midway between typical benign and typical malignant lesions, so the
  score is about 0 at the decision boundary.
- **scale**: roughly one standard deviation of the input across lesions, judged from the percentile table, so that the
  raw, unscaled inputs end up on comparable scales.
- **weight**: how strongly the measurement indicates malignancy, based on cytopathology and on what is generally known
  about this data set.

| group | features (weight) | rationale |
|---|---|---|
| contour irregularity | concave_points_worst (1.5), concave_points_mean (0.7), concavity_worst (0.5), concavity_mean (0.3), compactness_worst (0.2) | malignant nuclei have irregular, notched membranes; concave points of the worst nuclei is the strongest single marker |
| nuclear size | radius_worst (0.9), perimeter_worst (0.6), area_worst (0.5), radius_mean (0.3) | nuclear enlargement, most visible in the largest nuclei |
| chromatin | texture_worst (0.9), texture_mean (0.3) | hyperchromasia and coarse, uneven chromatin raise the variation in grey level |
| other shape | smoothness_worst (0.5), symmetry_worst (0.4) | uneven, asymmetric outlines |
| pleomorphism | radius_se (0.5), area_se (0.3) | malignant nuclei vary more in size, which raises the standard errors |

All weights are positive. I left out the fractal-dimension features and most `_se` features, because they separate the
classes weakly and in unclear directions. Many of the features overlap (size, for example, is spread across several
correlated inputs), so they share the weight between them rather than any one of them dominating.

## Dev results (1 of 10 evaluations used)
AUROC 0.9993, accuracy 0.9910, sensitivity 0.976, specificity 1.000, predicted malignant 36.0% (111 records).

I didn't tune the model any further after this first evaluation, so the dev set hasn't been used to adjust any weights.
I expect test performance to be similar: AUROC around 0.99 or higher.
