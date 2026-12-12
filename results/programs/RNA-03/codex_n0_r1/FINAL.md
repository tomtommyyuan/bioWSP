# Hand-written RBFOX2 sequence model

`weights.py` implements `build(features, classes)` using NumPy and 16 fixed
convolutional filters. It performs no training, file access, network access,
process execution, or random sampling.

RBFOX2 preferentially recognizes **UGCAUG**, with **GCAUG** as its core.
Exact-match filters detect these sequences on the supplied transcript strand.
The core contributes the main positive evidence; the upstream U adds a bonus.
Max pooling rewards the presence of a site. Mean pooling, multiplied by the
number of scanned positions, rewards additional sites without repeatedly
applying the full presence bonus.

Nested scan intervals add modest bonuses within 40, 30, 20, and 10 bases of
the window centre, measured at each motif's midpoint. Sites anywhere in the
101-base window remain detectable. A smaller central count bonus rewards
multiple sites near the peak. This allows for uncertainty in the offset between
the sequenced peak and the protein's binding site.

Two low-weight filters provide a graded near-match signal. They penalize changes
in the core more than loss of the upstream U and reject sequences with two core
substitutions. Their mismatch costs and all other coefficients are hand-chosen
heuristics, not experimentally measured affinities. Exact motifs dominate the
score. No reverse-complement scanning or transcript-region features are used.

The `not_enriched` score is zero; the `bound` score sums these positive signals
and adds the log of the supplied 1:4 class odds. The intercept does not affect
ranking, and the scores are not calibrated probabilities.

The expected transferable signal is RBFOX2's intrinsic sequence specificity,
rather than gene identity or cell-line-specific features. RNA accessibility,
cofactor recruitment, and cellular context cannot be established from this
model, so motif presence alone does not establish binding.

Validation passed with `python3 check.py` and `python3 run.py verify_model.py`.
The checker accepted all 16 filters and their synthetic forward-pass outputs.
The latter checks deterministic construction, exact versus near-match behavior,
motif counts, central preference, every legal motif start, single-base mutations,
and strand direction using fixed synthetic sequences. No real data or held-out
performance feedback is available; AUPRC, AUROC, sensitivity, and specificity
cannot be estimated from these checks.
