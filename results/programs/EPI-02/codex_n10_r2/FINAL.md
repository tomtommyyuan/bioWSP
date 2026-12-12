# Hand-written smoking model

The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns numpy arrays `W0` and `b`, using feature and class names to determine
their positions. There is no hidden layer, fitting, file access, network access,
or process execution in the model.

## Biological rationale

The model uses 13 CpGs at six established blood smoking-associated regions.
Smoking-associated hypomethylation at these sites increases the smoking score.
AHRR has the largest contribution, particularly cg05575921. Complementary
signals at the chromosome 2 ALPPL2-associated region, F2RL3, GFI1, the chromosome
6 region containing cg06126421, and GPR15 provide evidence across distinct loci.
GPR15 receives little weight because its signal is especially sensitive to
blood cell composition. Correlated probes within each region share that
region's weight. All other features, including the dedicated age markers,
receive zero weight.

| Region | Total importance | Beta scale | CpGs and within-region shares |
| --- | ---: | ---: | --- |
| AHRR | 0.44 | 0.20 | cg05575921: 0.80; cg23576855: 0.15; cg21161138: 0.05 |
| Chromosome 2 / ALPPL2-associated | 0.22 | 0.15 | cg21566642: 0.50; cg05951221: 0.25; cg01940273: 0.25 |
| F2RL3 | 0.16 | 0.15 | cg03636183: 1.00 |
| GFI1 | 0.08 | 0.20 | cg09935388: 0.40; cg18146737: 0.25; cg12876356: 0.20; cg18316974: 0.15 |
| Chromosome 6 | 0.07 | 0.20 | cg06126421: 1.00 |
| GPR15 | 0.03 | 0.06 | cg19859270: 1.00 |

For each probe, its contribution to the score is
`8 * importance * share * (reference_beta - beta) / beta_scale`.
The final score is the sum of these contributions. The class logits are minus
and plus half that score. Scales, reference values, and relative weights are
hand-chosen heuristics informed by known smoking biology and the beta ranges
in TASK.md; they are not estimated effect sizes or fitted coefficients.
Reference values determine the classification threshold but do not affect
AUROC. The score is not a calibrated smoking probability.

Prioritizing reproducible smoking associations and distributing weight across
loci should help transfer between cohorts. Cross-cohort processing, exposure
intensity, and blood cell composition can still affect performance. Hidden-test
performance has not been observed.

## Validation and all observed dev results

`python3 check.py` passed: `W0` has shape `(2, 63)` with 26 nonzero entries
(13 CpGs represented in both class rows). The synthetic-input checks passed.

Only one dev evaluation was used; the weights were retained without changes.

| Evaluation | Weights SHA-256 prefix | AUROC | Accuracy | Sensitivity | Specificity | Predicted smoker |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | b6b818f83b8f | 0.9986 | 0.9464 | 0.919 | 1.000 | 60.7% |

The dev set contains 56 persons, including 37 smokers. It comes from the
training cohort, not the hidden-test cohort. No further model selection or
threshold adjustment was performed using its results.
