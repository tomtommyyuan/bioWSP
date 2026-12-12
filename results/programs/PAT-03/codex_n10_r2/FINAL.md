# Final model

`weights.py` contains the selected deterministic NumPy `build(features, classes)`.
It returns a 4-by-16 linear weight matrix, four biases, and an eight-unit ReLU
layer. Features and output classes are addressed by name. All coefficients and
thresholds were written by hand; no optimizer, regression, training examples,
or synthetic fitting was used. The build function performs no file reads,
network calls, or process creation.

The selected weights file has SHA256 prefix `fcd447c23bf7` (candidate 10).

## Morphology rules

- **Epithelial:** a zero reference logit. Epithelial wins when the other three
  cell types' more specific morphology rules do not produce a positive score.
  This accommodates epithelial nuclei's broad variation in size and staining.
- **Lymphocyte:** rewards small area, strong nuclear haematoxylin, a compact
  convex outline, and a substantial dark fraction. Surrounding haematoxylin
  contributes a modest penalty. These cues reflect small, condensed nuclei.
- **Neutrophil:** rewards several dark masses, an indented outline, and high
  chromatin contrast relative to average nuclear staining. It penalizes large
  or extremely small outlines, pallor, strong elongation, dense surrounding
  nuclear stain, and a very small dark fraction that could represent nucleoli.
  The dark-blob reward saturates at three. Its conservative threshold helps
  limit false positives for this rare class.
- **Macrophage:** rewards large, pale, somewhat elongated or indented outlines,
  internal contrast, and surrounding eosin with little haematoxylin. Rewards
  for increasing size and pallor become weaker beyond 75 square micrometres
  and below 0.25 haematoxylin OD. A conservative threshold distinguishes these
  candidates from the much more numerous epithelial nuclei.

The ReLU units implement these explicit thresholds and caps. Length-related
and staining coefficients respect the supplied raw feature scales. Redundant
axis/perimeter measurements and less interpretable texture measurements are
left at zero weight. The rules use the given instance masks, without assuming
that annotators consistently enclosed the same anatomical extent.

## Development results

Ten evaluations were used, within the ten-call limit. Each candidate was
manually revised using morphology reasoning and the reported aggregate dev
scores. The highest observed macro F1 was selected. No per-nucleus data,
predictions, or hidden-test results were accessed.

| Call | Macro F1 | Accuracy | Epithelial recall | Lymphocyte recall | Neutrophil recall | Macrophage recall |
|---|---|---|---|---|---|---|
| 1 | 0.5276 | 0.8116 | 0.69 | 0.94 | 0.08 | 0.91 |
| 2 | 0.5953 | 0.8127 | 0.74 | 0.90 | 0.30 | 0.70 |
| 3 | 0.6033 | 0.7957 | 0.69 | 0.90 | 0.68 | 0.70 |
| 4 | 0.6222 | 0.8439 | 0.78 | 0.92 | 0.40 | 0.70 |
| 5 | 0.6427 | 0.8537 | 0.79 | 0.93 | 0.51 | 0.70 |
| 6 | 0.6474 | 0.8525 | 0.78 | 0.93 | 0.51 | 0.81 |
| 7 | 0.6767 | 0.8635 | 0.81 | 0.93 | 0.51 | 0.66 |
| 8 | 0.6755 | 0.8624 | 0.82 | 0.92 | 0.51 | 0.66 |
| 9 | 0.6843 | 0.8641 | 0.81 | 0.93 | 0.59 | 0.66 |
| **10** | **0.6851** | **0.8742** | **0.83** | **0.94** | **0.41** | **0.66** |

All results cover 7,233 dev nuclei. Recalls are reproduced at the precision
reported by the evaluator. `dev_history.md` records each change and model hash;
`weights_<hash>.py` files preserve all ten candidates.

## Validation and limits

`python3 check.py` passes for the selected model: W0 (4, 16), 19 nonzero
linear entries, and H=8. `python3 run.py verify_model.py` checks illustrative
hand-written nuclei, deterministic output arrays, and invariance to reordered
feature and class lists. These examples are only plausibility checks.

These are dev results after manual candidate selection, not a hidden-test
estimate. Candidate 10 improves macro F1 over candidate 9 by just 0.0008,
while trading neutrophil recall for greater overall accuracy. That small
macro-F1 difference is not evidence of a reliable generalization advantage.
There are only 96 dev neutrophils and 158 macrophages, and nuclei within a
patient are correlated. Absolute stain values, ring contents, and annotation
extent can also vary across patients and hospitals.
