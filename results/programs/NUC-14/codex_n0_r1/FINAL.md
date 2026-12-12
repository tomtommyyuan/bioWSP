# Hand-written CTCF occupancy model

`weights.py` defines the deterministic NumPy `build(features, classes)` function.
It returns the requested linear terms and a 39-unit ReLU layer. The occupied
logit contains the score; the not-occupied logit is zero. Every coefficient,
threshold, and base preference is hand-set. No training, parameter search,
data inspection, network access, or fitted calibration is used.

The main predictor is local PC-3 DNase accessibility: 75% of the 101-bp signal
and 25% of the motif signal, followed by a continuous piecewise-linear function
with diminishing slopes. This gives useful separation among low signals while
limiting the influence of unusually strong accessible regions. A smaller,
saturating contribution uses the 1-kb signal. Peak overlap adds evidence, and
distance subtracts evidence up to about 32 kb, beyond which the penalty stops
increasing. A bounded local-versus-broad signal contrast favors accessibility
centered on the candidate. A much smaller footprint bonus allows for protection
of the motif relative to its surroundings; aggregate DNase signal cannot establish
a true base-resolution footprint.

Sequence contributes through an approximate, hand-written 15-base CTCF core
matrix with consensus `CCACCAGGGGGCGCT` and degenerate alternatives. This is
biological prior knowledge, not the actual unavailable HOCOMOCO matrix. The
model checks all six placements within the 20-base candidate, in both
orientations, to tolerate uncertainty in the collection's core alignment and
orientation convention. A match contributes
`0.32 * clip(sum(log(4 * base_preference)) - 7, 0, 6)`.
The model sums these rectified, capped contributions; it is not a maximum
operation. Usually only one placement supplies substantial evidence. Bases
outside the 20-base candidate receive zero weight.

CTCF affinity should help distinguish motif candidates, while accessibility in
the same cell line should supply the strongest evidence that binding is possible.
Concentrated DNase signal and peak overlap add location-specific support. The
sequence contribution is deliberately secondary because every candidate already
passed a motif threshold and the exact generating motif matrix is unavailable.
The model does not infer methylation from CpG sequence alone.

The intercept is a heuristic decision threshold; it does not affect AUPRC or
AUROC, and the logits are not calibrated probabilities. Generalization depends
on these biological assumptions. No real-data performance can be measured in
this setting.

Validation uses `python3 check.py` for the supplied structural/sandbox checks and
`python3 run.py verify_model.py` for synthetic checks of motif recognition,
accessibility effects, the piecewise formulas, determinism, and invariance to
reordering feature and class names. Synthetic examples are implementation
checks, not evidence of predictive performance or inputs for fitting.

Both commands passed. The supplied checker confirmed finite, correctly shaped
weights with 39 hidden units. The synthetic checks also confirmed the independent
accessibility formula across its hinge points and the bounded distance penalty.
