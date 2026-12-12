# Hand-set model: malignant vs benign from nuclear morphometry

## What it does
The score (`logits[1] - logits[0]`; `logits[0]` is held at 0) is a weighted sum of 12 standardized features:

    score = sum_i w_i * (x_i - m_i) / s_i  + 0.3  - (caps)

- `m_i` is the midpoint between my remembered benign and malignant class means for feature i, and `s_i` is its
  approximate overall standard deviation. Both are constants I wrote from memory of this kind of data. Nothing was
  fitted.
- `w_i` is an importance weight in standard-deviation units:

| group | feature (weight) |
|---|---|
| contour concavity | concave_points_worst (1.0), concave_points_mean (0.4), concavity_worst (0.25) |
| nuclear size | radius_worst (0.5), perimeter_worst (0.3), area_worst (0.3) |
| size variation between nuclei | area_se (0.3), radius_se (0.15) |
| chromatin / grey-level texture | texture_worst (0.6), texture_mean (0.15) |
| contour roughness, asymmetry | smoothness_worst (0.4), symmetry_worst (0.25) |

- The hidden layer has 3 ReLU units. For area_se, radius_se and area_worst, each unit computes `relu(z - 3)` and
  subtracts it again. This caps each of those three features at +3 SD, so one heavy-tailed outlier (a very large
  standard error or area) can't take over the ranking.
- The +0.3 offset moves the score > 0 cut-off slightly toward the benign side, because benign nuclei vary less
  than malignant ones.

## Why I expect it to work
- The cytology points the same way. Malignant breast nuclei are larger, more pleomorphic (bigger SE values),
  hyperchromatic with coarse chromatin (higher grey-level SD, i.e. texture), and have irregular, indented outlines
  (concave points and concavity). The "worst" summaries (mean of the three largest nuclei) pick up the most
  atypical nuclei best. In the published work on this data set, worst-concave-points, worst-size and worst-texture
  are the strongest single discriminators, and a linear rule on a few of them reaches about 97% accuracy.
- All the weights are positive and spread over several correlated features. That makes the ranking robust: no
  single noisy measure decides it, and none of the unstable negative weights that collinearity produces when a
  model is fitted.
- Features with weak or unclear meaning get no weight: the fractal dimensions, most SE shape terms, and
  compactness, whose described formula doesn't match its values.

## Checks done
- `python3 check.py` passes. W0 is (2, 30) with 12 nonzero weights; H = 3.
- `probe.py`, run with `python3 run.py probe.py`, scores inputs built from the table and from my remembered class
  means. They come out in the expected order: 1st percentile −7.4 < median −1.4 < benign profile −2.8 /
  malignant profile +3.4 < 99th percentile +12.1. The median comes out benign, as it should with 37% of records
  malignant.
- There was no real data, so I couldn't measure performance. I expect a test AUROC around 0.98–0.99, and
  accuracy in the mid-90s at the score > 0 cut-off.
