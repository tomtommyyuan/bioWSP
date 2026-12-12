# Final model: hand-weighted linear score for malignancy (WDBC)

## What it does
A linear model (no hidden layer). Only the `malignant` logit is nonzero, so
score = sum_i z_i * (x_i - median_i) / s_i - bias, where:
- `median_i` is the training median from TASK.md and `s_i = (p99_i - p1_i) / 4.65` is a robust spread
  (about one standard deviation if the data were normal), so each weight is set in comparable "z-units".
- `z_i` is a hand-set importance, based on what is known about malignant vs benign nuclei in this data set:
  - **Irregular contour** (strongest): concave_points_worst 2.0, concave_points_mean 1.5, concavity_worst 0.8,
    concavity_mean 0.6, compactness_worst/mean 0.3/0.2.
  - **Nuclear size** (enlarged nuclei): perimeter_worst 1.2, radius_worst 1.0, area_worst 1.0, and 0.5 each for
    radius/perimeter/area_mean; size variability radius_se 0.6, area_se 0.6, perimeter_se 0.3.
  - **Texture / chromatin** (variation in grey levels): texture_worst 1.0, texture_mean 0.6.
  - **Other shape**: smoothness_worst 0.6, smoothness_mean 0.2, symmetry_worst 0.5.
  - **Small negative weights** for compactness_se, fractal_dimension_se (-0.3) and fractal_dimension_mean (-0.2).
    Once size and concavity are accounted for, these lean benign, as they do in published multivariable fits
    on this data set.
- Bias: the class boundary is put 0.35 z-units above the median on every positive-weight feature. The median
  record is benign, since about 63% of records are. I checked this boundary with `run.py` (`test_profiles.py`)
  on typical benign and malignant class-mean profiles that I remembered from the literature (not data). The
  benign profile scored about -9 and the malignant one about +11.

## Why I expect it to work
On WDBC, malignancy separates well along a few correlated directions: nuclear size, concave points and concavity,
and texture. The "worst" summaries are the most discriminative. A sum of these signals with roughly balanced
weights ranks records almost as well as a fitted model. Spreading the weight over many correlated features also
makes it robust: no single measurement dominates.

## Dev results (2 of 10 evaluations used)
1. OFFSET 0.45: AUROC 0.9997, accuracy 0.973, sensitivity 0.927, specificity 1.000, predicted malignant 34.2%.
2. OFFSET 0.35 (final): AUROC 0.9997, accuracy 0.991, sensitivity 0.976, specificity 1.000, predicted malignant 36.0%.

The only change between the two was the threshold, which leaves AUROC unchanged. I lowered it because the first
run's sensitivity was low for a diagnostic setting. Because the second value was chosen after seeing dev results,
the dev accuracy, sensitivity and specificity are slightly optimistic. The test set may come out somewhat lower.
