# Final model

A hand-set linear score (no hidden layer). Only `W0[malignant]` and `b[malignant]` are nonzero, so
`score = w · x + c`.

## How the weights are made
1. Each input is put on a robust z-scale taken from the TASK.md table:
   `z = (x - median) / ((p99 - p1) / 4.65)`. (p1 to p99 covers about 4.65 SD for a normal distribution.)
   This sizes every weight to its input's real range, and it ignores the misleading descriptions of
   `compactness` and `concave_points`.
2. Prior weights on those z values, based on known cytology of malignant nuclei and on what the WDBC
   literature reports:
   - **Contour irregularity**, the strongest single sign: concave_points_worst 1.0, concave_points_mean 0.5,
     concavity_worst 0.3, concavity_mean 0.2.
   - **Nuclear size** (enlarged nuclei): radius_worst 0.6, perimeter_worst 0.4, area_worst 0.3, radius_mean 0.1.
   - **Chromatin texture** (grey-level variation): texture_worst 0.5, texture_mean 0.3.
   - **Outline roughness and asymmetry**: smoothness_worst 0.35, symmetry_worst 0.25.
   - **Variation in size between nuclei** (pleomorphism): radius_se 0.3, area_se 0.1.
   - compactness_se −0.1, a small correction because it overlaps with size and concavity.
     The other compactness and fractal-dimension terms get weight 0, since they add little once
     concavity and size are in the score.
3. The intercept puts the threshold (score = 0) halfway between the score of a typical benign record and
   that of a typical malignant record. Both profiles use class means for WDBC as I remember them from the
   literature, written as constants, not computed from data. This only affects accuracy, sensitivity and
   specificity. AUROC depends only on the ranking.

## Why I expect it to work
In WDBC the classes separate mostly along one direction: "big, irregular, coarse-textured nuclei". Worst
concave points, worst radius/perimeter/area and worst texture are each strong predictors on their own.
Published models using just three features (worst area, worst smoothness, mean texture) reach about 97%
accuracy. A sum of these correlated signals with reasonable weights should rank records almost as well as
a fitted logistic regression, which reaches about 0.99 AUROC on this data. I expect a test AUROC of about
0.98–0.99.

## What was checked
- `python3 check.py` passes. The model runs and the shapes and values are valid.
- `probe.py`, run with `python3 run.py probe.py` on inputs I built, not real data, gives these scores:
  - benign mean profile: −3.7
  - malignant mean profile: +3.7
  - the training median: −2.1 (benign side, as expected, since about 63% of records are benign)
  - all inputs at the 1st percentile: −9.2
  - all inputs at the 99th percentile: +14.5

There is no real data here, so none of these numbers measure performance on actual records.
