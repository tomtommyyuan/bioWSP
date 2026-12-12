# Hand-written CTCF loop model

`weights.py` implements `build(features, classes)` with NumPy arrays and 24
ReLU units. All coefficients and breakpoints are specified by hand. The
`not_called` logit is zero; the `called_loop` logit is the ranking score.
Construction is deterministic, uses feature and class names, and performs no
file access, network access, process execution, training, or fitting.

The score combines these biological and assay assumptions:

- **Distance:** the prior peaks near 63 kb and falls increasingly steeply
  toward 2 Mb. A modest reduction below 63 kb represents difficulty resolving
  loop enrichment near the Hi-C diagonal. These are heuristic breakpoints,
  not a reconstruction of the published caller's exclusions.
- **CTCF occupancy:** both peaks contribute, with additional weight on the
  weaker peak because stable loop anchoring requires two effective barriers.
  Benefits diminish above log1p signal 5.5 and saturate at 6.2.
- **Motif strength:** scores between 10 and 20 bits add modest support, with
  extra weight on the weaker motif. Higher scores saturate. Missing matches
  receive a small penalty; their encoded zero is treated as censored evidence.
- **Orientation:** reliable convergent, tandem, and divergent pairs receive
  orientation contributions of +3.2, 0, and -0.6. A known inward-facing motif
  with an unknown partner receives partial credit. Absent and strand-tied
  motifs cannot establish convergence; arbitrary tied strand assignments do
  not affect the score. Reflecting the genomic axis leaves the score unchanged.

Convergent CTCF barriers and strong occupancy should favor cohesin retention,
while genomic separation and assay resolution influence whether an interaction
is published as a loop. The model ranks that publication label. It does not
interpret every uncalled pair as biologically noninteracting. Without contact
counts, intervening barriers, or cohesin measurements, many important factors
remain unobserved.

The reference intercept is -6.4, approximately the log odds of the natural
prevalence reported in the task. Feature contributions change those odds, so
the final scores are **not calibrated probabilities**. The intercept does not
affect AUPRC; the score-zero threshold is only a heuristic.

Validation passed with `python3 check.py` and `python3 run.py verify_model.py`.
The checker accepted all array shapes and values and ran synthetic inference.
The latter script checks synthetic orientation and distance rankings, monotonic
anchor evidence, reflection symmetry, tied-strand invariance, determinism,
and feature/class reordering. No real pairs or labels are used, and no
predictive performance estimate is available before the hidden test.
