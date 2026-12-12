# Final model

`weights.py` contains a deterministic, manually authored model with a 2-by-12
linear matrix and 19 ReLU units. It returns numpy arrays and uses feature and
class names to assign their positions. `build()` performs no file access,
network access, process execution, training, or fitting.

The score rewards proximity and active chromatin, emphasizing the captured
promoter. Detection requires sufficient contact read evidence even after
CHiCAGO adjusts its background for distance. The distance contribution is
`-1.5*d - 1.125*relu(-d - 1.5)`, where `d` is standardized log distance.
Thus the score decreases with distance, but the benefit of further proximity
is weaker below `d = -1.5`. Very short separation alone need not indicate
a contact enriched above the assay's local background.

Histone-mark contributions use `weight * clip(x, low, high)`:

| Feature | Weight | Low | High |
|---|---:|---:|---:|
| other_end_enhancer_fraction | 0.15 | -0.85 | 1.5 |
| other_end_h3k4me1_fraction | 0.10 | -2.0 | 1.0 |
| other_end_h3k4me1_signal | 0.25 | -2.5 | 2.0 |
| other_end_h3k27ac_signal | 0.45 | -1.7 | 2.5 |
| bait_h3k4me1_fraction | 0.20 | -1.1 | 1.5 |
| bait_h3k27ac_fraction | 0.25 | -0.5 | 2.0 |
| bait_h3k4me1_signal | 0.30 | -2.5 | 2.5 |
| bait_h3k27ac_signal | 0.90 | -2.5 | 2.5 |

H3K27ac receives more weight as an activity mark; H3K4me1 supplies supporting
evidence of regulatory chromatin. Because the enhancer candidates already
carry both marks, promoter activity receives greater weight. Clipping limits
the influence of extreme peaks and coverage fractions. The separate enhancer
H3K27ac fraction is unused because it largely duplicates the common enhancer
coverage feature. Promoter H3K4me1 and H3K27ac presence add 0.50 and 1.40,
respectively. These flags distinguish an absent peak from an observed peak
with mean signal; imputed zero signals themselves contribute zero.

A modest interaction penalty discourages strongly unequal activity at the
two ends. Define

```
E = 0.40*other_end_h3k4me1_signal + 0.60*other_end_h3k27ac_signal
P = 0.25*bait_h3k4me1_signal + 0.75*bait_h3k27ac_signal
    + 0.25*bait_h3k4me1_present + 0.75*bait_h3k27ac_present - 0.50
```

The score subtracts `0.35 * max(abs(E - P) - 0.75, 0)`, implemented with two
ReLU units. This is a biological hypothesis about joint activity, not evidence
that a particular enhancer regulates the captured gene. The fixed score
intercept is -3.2, chosen approximately from the stated rare-positive prior.
The `not_detected` logit is zero. These scores are intended for ranking and
are not calibrated contact probabilities.

# Dev evaluations

All ten permitted evaluations were used, each on a manually specified
candidate. Dev metrics guided selection among these hypotheses; there was
no numerical weight fitting, optimizer, regression, or access to individual
examples or labels. The dev set has 17,753 pairs and a reported detected
rate of 4.28%. Threshold metrics below use `score > 0`.

| Call | Candidate | AUPRC | AUROC | Sensitivity | Specificity | Predicted detected |
|---|---|---:|---:|---:|---:|---:|
| 1 | Distance only | 0.0844 | 0.7180 | 0.007 | 0.9948 | 0.53% |
| 2 | Linear distance and activity | 0.1212 | 0.7356 | 0.215 | 0.9544 | 5.28% |
| 3 | Bounded activity, stronger presence effects, weaker short-distance benefit | 0.1294 | 0.7460 | 0.270 | 0.9427 | 6.64% |
| 4 | Negative coverage effects as a fragment-size proxy | 0.1023 | 0.7156 | 0.174 | 0.9557 | 4.98% |
| 5 | Candidate 3 with weaker distance dependence | 0.1145 | 0.7207 | 0.196 | 0.9562 | 5.04% |
| 6 | Candidate 3 with stronger distance dependence | 0.1328 | 0.7567 | 0.345 | 0.9167 | 9.45% |
| 7 | Candidate 6 with more emphasis on promoter activity | 0.1397 | 0.7667 | 0.441 | 0.8806 | 13.32% |
| 8 | Candidate 7 with unrestricted short-distance benefit | 0.1284 | 0.7636 | 0.464 | 0.8613 | 15.26% |
| 9 | Candidate 7 with continued rewards beyond promoter clipping thresholds | 0.1386 | 0.7672 | 0.453 | 0.8757 | 13.84% |
| **10** | **Candidate 7 with partner-activity mismatch penalty; final** | **0.1405** | **0.7699** | **0.401** | **0.8981** | **11.47%** |

The final evaluated `weights.py` SHA-256 prefix is `c3e2346c9b3a`.
The evaluator did not print accuracy; using its rounded prevalence,
sensitivity, and specificity gives approximately 87.68% accuracy.
The zero threshold predicts more contacts than the observed detected rate;
threshold calibration was not the ranking objective.

The final candidate has the highest observed dev AUPRC. Its small improvement
over candidate 7 is not evidence of a statistically established advantage.
Selection on these dev chromosomes can make dev performance optimistic;
hidden-test performance remains unknown. Histone marks and distance do not
identify loop anchors, domain boundaries, capture efficiency, or read depth.
The model predicts assay detection, not the absence or presence of all physical
contact or a proven regulatory relationship.

# Validation

`python3 check.py` validates the final model's shapes, finite weights, and
synthetic execution. `python3 run.py verify_model.py` checks deterministic
construction, invariance to feature/class ordering, decreasing scores with
distance, increased scores for representative active partners, presence-mask
behavior, and saturation of extreme enhancer coverage. All inputs to these
behavior checks are synthetic; no weights are estimated from them.
