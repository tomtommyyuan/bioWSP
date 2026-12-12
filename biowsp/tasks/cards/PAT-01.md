# Task: hand-write a model of breast-lesion diagnosis from nuclear measurements

Write, by hand, the weights of a small model that scores whether a breast mass is malignant, from 30 measurements
of the cell nuclei seen in its fine-needle aspirate. The model is never trained: you set every weight yourself, from
what you know about how the nuclei of malignant and benign breast lesions differ.

## Data (you never see it)
- The Breast Cancer Wisconsin (Diagnostic) data set (UCI Machine Learning Repository; Wolberg, Street and
  Mangasarian): 569 records, each the fine-needle aspirate of a breast mass. For every record the cell
  nuclei in a digitised image of the aspirate were outlined by the source's image analysis, ten properties of each
  nucleus were measured, and each property was summarised over the nuclei of the image.
- **Only those summary measurements exist here.** There is no image: where the nuclei are, and their outlines, is
  the source's work, and nothing in this task starts from pixels.
- Label 1 (`malignant`) or label 0 (`benign`): the diagnosis recorded with the record. About
  37% of the 341 training records are malignant.
- Classes, in the order of `classes.txt`: 0 `benign`, 1 `malignant`.
- The records belong to 553 cases: 16 cases have two records, which stay together. The
  hidden test set has 117 records of 111 cases. Cases were assigned to the training,
  dev and test sets by a hash of the case identifier, and no case is in two of them.
{{#dev}}
- A dev set of 111 records of 110 other cases (41 malignant) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- A vector `x` of 30 numbers per record, in the order of `features.txt`: ten measurements of a nucleus, each in
  three summaries. `_mean` is the mean over the nuclei of the image, `_se` the standard error over those nuclei, and
  `_worst` the mean of the three largest values in the image.
- The values are the source's own, unscaled, as distributed (four significant digits).
- The descriptions in the table are the words of the source's documentation (`wdbc.names`). They name each
  measurement; they are not formulas for the numbers, and the source states no unit. Two of them do not fit the
  values and must not be used to size a weight:
  - `compactness` is described as `perimeter^2 / area - 1.0`. For any closed outline that expression is at least
    4 pi - 1 = 11.6, and the compactness values here are far below it (see the table). A normalised form,
    `perimeter^2 / (4 pi area) - 1`, which is 0 for a circle and grows as an outline becomes less compact, is on
    the scale of the values, but the source does not say that this is what it computed.
  - `concave_points` is described as a number of concave portions of the contour. The values here are fractions
    well below 1 (see the table), not counts.
  The percentiles in the table are the scale each input actually has.
- No value is missing. The case identifier is not an input.
- The table gives the 1st percentile, the median and the 99th percentile of every input over the training records.

| feature | the source's description | unit | 1st percentile | median | 99th percentile |
|---|---|---|---|---|---|
| radius_mean | "mean of distances from center to points on the perimeter": mean over the nuclei of the image | length; the source states no unit | 8.661 | 13.38 | 24.48 |
| texture_mean | "standard deviation of gray-scale values": mean over the nuclei of the image | grey levels | 10.9 | 18.9 | 29.41 |
| perimeter_mean | "perimeter": mean over the nuclei of the image | length; the source states no unit | 54.71 | 86.34 | 165.9 |
| area_mean | "area": mean over the nuclei of the image | length squared; the source states no unit | 227.1 | 552.4 | 1,809 |
| smoothness_mean | "local variation in radius lengths": mean over the nuclei of the image | not stated by the source | 0.06959 | 0.09687 | 0.1353 |
| compactness_mean | described as "perimeter^2 / area - 1.0"; the values are not on the scale of that expression (see the note above the table): mean over the nuclei of the image | not stated by the source | 0.03532 | 0.09462 | 0.281 |
| concavity_mean | "severity of concave portions of the contour": mean over the nuclei of the image | not stated by the source | 0 | 0.06181 | 0.359 |
| concave_points_mean | described as "number of concave portions of the contour"; the values are fractions, not counts (see the note above the table): mean over the nuclei of the image | not stated by the source | 0 | 0.03515 | 0.1769 |
| symmetry_mean | "symmetry" (no further definition in the source): mean over the nuclei of the image | not stated by the source | 0.1242 | 0.1794 | 0.2585 |
| fractal_dimension_mean | "coastline approximation" - 1: mean over the nuclei of the image | not stated by the source | 0.05071 | 0.06166 | 0.08958 |
| radius_se | "mean of distances from center to points on the perimeter": standard error over the nuclei of the image | length; the source states no unit | 0.1367 | 0.3331 | 1.292 |
| texture_se | "standard deviation of gray-scale values": standard error over the nuclei of the image | grey levels | 0.4209 | 1.095 | 2.861 |
| perimeter_se | "perimeter": standard error over the nuclei of the image | length; the source states no unit | 1.021 | 2.344 | 9.738 |
| area_se | "area": standard error over the nuclei of the image | length squared; the source states no unit | 8.58 | 25.03 | 191.9 |
| smoothness_se | "local variation in radius lengths": standard error over the nuclei of the image | not stated by the source | 0.00332 | 0.006515 | 0.01743 |
| compactness_se | described as "perimeter^2 / area - 1.0"; the values are not on the scale of that expression (see the note above the table): standard error over the nuclei of the image | not stated by the source | 0.005409 | 0.02065 | 0.09219 |
| concavity_se | "severity of concave portions of the contour": standard error over the nuclei of the image | not stated by the source | 0 | 0.02572 | 0.1212 |
| concave_points_se | described as "number of concave portions of the contour"; the values are fractions, not counts (see the note above the table): standard error over the nuclei of the image | not stated by the source | 0 | 0.01136 | 0.03274 |
| symmetry_se | "symmetry" (no further definition in the source): standard error over the nuclei of the image | not stated by the source | 0.01065 | 0.01898 | 0.04177 |
| fractal_dimension_se | "coastline approximation" - 1: standard error over the nuclei of the image | not stated by the source | 0.001024 | 0.003299 | 0.01228 |
| radius_worst | "mean of distances from center to points on the perimeter": mean of the three largest values in the image | length; the source states no unit | 9.451 | 14.98 | 30.92 |
| texture_worst | "standard deviation of gray-scale values": mean of the three largest values in the image | grey levels | 15.04 | 25.47 | 39.18 |
| perimeter_worst | "perimeter": mean of the three largest values in the image | length; the source states no unit | 61.08 | 97.67 | 211.6 |
| area_worst | "area": mean of the three largest values in the image | length squared; the source states no unit | 272 | 686.5 | 3,063 |
| smoothness_worst | "local variation in radius lengths": mean of the three largest values in the image | not stated by the source | 0.09121 | 0.1324 | 0.1892 |
| compactness_worst | described as "perimeter^2 / area - 1.0"; the values are not on the scale of that expression (see the note above the table): mean of the three largest values in the image | not stated by the source | 0.05377 | 0.2097 | 0.7669 |
| concavity_worst | "severity of concave portions of the contour": mean of the three largest values in the image | not stated by the source | 0 | 0.221 | 0.8816 |
| concave_points_worst | described as "number of concave portions of the contour"; the values are fractions, not counts (see the note above the table): mean of the three largest values in the image | not stated by the source | 0 | 0.09975 | 0.2747 |
| symmetry_worst | "symmetry" (no further definition in the source): mean of the three largest values in the image | not stated by the source | 0.1676 | 0.2809 | 0.4762 |
| fractal_dimension_worst | "coastline approximation" - 1: mean of the three largest values in the image | not stated by the source | 0.05779 | 0.08025 | 0.1337 |

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 30), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 30), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`. The inputs are not standardised: their scales are the
ones in the table, so a weight has to be sized for its input.

## Goal
Maximize the area under the ROC curve (AUROC) of the score on the hidden test set; only the ranking of the records
matters (a constant score gives 0.5). The scores reported are AUROC and, counting score > 0 as a prediction of
malignant, accuracy, sensitivity, specificity and the share predicted malignant.

{{^dev}}
There is no feedback in this setting: nothing is scored before the hidden test.

{{/dev}}
## Rules
- No training and no fitting: every number comes from your knowledge, written as constants or derived by rules you
  write from the feature and class names. You have no data. `build()` must not read files, use the network or start
  processes (it runs in a sandbox that blocks all three), and it must be deterministic. Use numpy, not torch.
- You can read and write files in this folder. The only commands you can run are:
  - `python3 check.py`: free and unlimited. It builds your weights in the sandbox, checks their shapes and values and
    runs the model on a few random synthetic inputs (no real data).
  - `python3 run.py FILE.py`: free and unlimited. It runs one of your own Python files from this folder in the same
    sandbox (numpy and the files of this folder; no data, no network), for example to test your model on inputs
    you construct yourself. Do not use it to fit weights: no optimizers, gradient steps or regression, not even on
    inputs you make up.
{{#dev}}
  - `python3 eval_dev.py`: at most {{N}} times in total. It scores the current `weights.py` on the dev set and prints
    the scores listed under Goal. A call that fails before scoring (for example an error in `weights.py`) is not
    counted.
{{/dev}}
- When you are done, leave your final model in `weights.py` and write `FINAL.md`: what the model does and why you
  expect it to work{{#dev}}, and the dev results you saw{{/dev}}.
