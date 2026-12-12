The final model is in `weights.py`. It is a deterministic, hand-written model
with a linear branch and 10 ReLU units. No training examples, optimizers,
regression, or fitted parameters were used. Aggregate dev results guided the
selection between ten manually specified models; call 10 had the highest dev
AUPRC and is the final model. No hidden test results were available.

The `not_detected` logit is zero. The `detected` logit, hence the ranking score, is

```
-4 - 3 * max(log10_distance, -1)
   + sum(coefficient * min(feature, cap))
   + 0.8 * bait_h3k4me1_present + 1.0 * bait_h3k27ac_present
```

Here all continuous features, including distance, are on the supplied
standardized scale. The sum uses the following explicit coefficients and caps:

| Feature | Coefficient | Upper cap |
| --- | --- | --- |
| other_end_enhancer_fraction | 0.060 | 1.5 |
| other_end_h3k4me1_fraction | 0.025 | 1.5 |
| other_end_h3k27ac_fraction | 0.040 | 1.5 |
| other_end_h3k4me1_signal | 0.100 | 2.5 |
| other_end_h3k27ac_signal | 0.275 | 2.5 |
| bait_h3k4me1_fraction | 0.400 | 2.0 |
| bait_h3k27ac_fraction | 0.400 | 2.0 |
| bait_h3k4me1_signal | 0.800 | 2.5 |
| bait_h3k27ac_signal | 0.800 | 2.5 |

Nine ReLU units implement upper saturation; one implements the distance
plateau. All coefficients, caps, and breakpoints are constants. `build` looks
up feature and class names and returns NumPy arrays without reading files,
using the network, starting processes, or using randomness.

Contact generally decreases with genomic separation. A log-distance penalty
encodes that prior, while the short-distance plateau limits the advantage of
local background contacts: CHiCAGO already models distance-dependent background.
The plateau is a heuristic, not an inferred physical cutoff.

Enhancer fragments were already selected for overlapping H3K4me1/H3K27ac peaks,
so their additional mark strength gets modest weight. Promoter marks add
evidence of an active regulatory environment at the captured end. Weak weights
on enhancer coverage avoid heavily counting the nearly redundant common-mark
and H3K27ac fractions twice. Saturation limits domination by extreme enrichment
or coverage values. Presence flags distinguish missing promoter peaks from
present peaks with mean-strength signals; imputed zero signals contribute zero.

These are priors for assay detection, not proof of a regulatory relationship.
The inputs cannot identify specific loops, domain boundaries, or capture/read
biases. The model does not imply that a negative example never contacts.

Dev evaluations (recorded in call order; 10 calls maximum):

| Call | Model | AUPRC | AUROC | Sensitivity | Specificity | Predicted detected |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Distance only, coefficient -1.5, intercept -4 | 0.0844 | 0.7180 | 0.034 | 0.9786 | 2.20% |
| 2 | Distance plus positive enhancer/promoter activity priors | 0.1043 | 0.7412 | 0.130 | 0.9658 | 3.84% |
| 3 | Twice the activity contributions of call 2 | 0.1090 | 0.7262 | 0.262 | 0.9312 | 7.71% |
| 4 | Call 3 with upper saturation of continuous activity | 0.1092 | 0.7268 | 0.241 | 0.9413 | 6.65% |
| 5 | Saturated activity; enhancer weight 1x, promoter weight 3x | 0.1275 | 0.7579 | 0.300 | 0.9297 | 8.02% |
| 6 | Saturated activity; enhancer weight 0.5x, promoter weight 4x | 0.1288 | 0.7635 | 0.394 | 0.8961 | 11.63% |
| 7 | Call 6 with balanced H3K4me1/H3K27ac promoter contributions | 0.1301 | 0.7692 | 0.397 | 0.8973 | 11.52% |
| 8 | Call 7 with distance slope -0.75 below -1 and -2 above -1 | 0.1386 | 0.7777 | 0.411 | 0.8993 | 11.40% |
| 9 | Call 7 with distance slope -0.25 below -1 and -2.5 above -1 | 0.1428 | 0.7822 | 0.424 | 0.8956 | 11.81% |
| 10 | Final: call 7 with a distance plateau below -1 and slope -3 above -1 | **0.1452** | **0.7832** | **0.449** | **0.8838** | **13.05%** |

The dev set has 17,753 pairs and 4.28% detected contacts. Threshold metrics use
score > 0. All ten allowed evaluations were used. The evaluator did not print
accuracy; the rounded final prevalence, sensitivity, and specificity imply
approximately 86.52% accuracy. The intercept is a heuristic and does not
calibrate a probability. Ranking was the objective, and the default threshold
predicts more positives than the observed prevalence.

The final dev AUPRC is about 1.72 times the distance-only baseline and 3.39 times
the dev detected prevalence. Dev-guided model selection can be optimistic;
performance on the held-out test chromosomes remains unknown.

Validation uses `python3 check.py` for the required sandbox/shape checks and
`python3 run.py validate_model.py` for synthetic checks of distance behavior,
monotone and saturating mark effects, presence effects, feature/class order
invariance, finite scores, and deterministic weights. The validation script
contains no fitting or experimental data.

Both validation commands passed for the final model. Its numerical weights are
unchanged from evaluation 10; only explanatory comments were added afterward.
