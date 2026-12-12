# Hand-written CTCF loop-ranking model

`weights.py` implements the specified two-class model with 31 ReLU units.
Every coefficient and breakpoint is hand-set. `build(features, classes)`
uses numpy, indexes inputs and classes by name, and performs no file access,
network access, process creation, randomness, training, or fitting.

The score combines four biological priors:

- **Directional barriers:** reliable convergent motifs receive a score of
  +3, tandem motifs 0, and divergent motifs -1. Missing or tied strands use
  approximate averaging over the possible orientations in odds space. Each
  absent motif also incurs a modest penalty; a strand tie does not.
- **Both anchors must bind CTCF:** occupancy at the weaker anchor carries
  the largest weight. Both individual occupancies also contribute, with
  diminishing gains and eventual saturation at high signal.
- **Sequence support:** motif strength above the 8.28-bit scan threshold
  provides a smaller, saturating bonus, emphasizing the weaker motif.
  Its influence is modest because occupancy is already measured.
- **Distance:** a continuous piecewise-linear function of log distance has
  a broad maximum around 50–100 kb, mildly penalizes the shortest eligible
  pairs, and increasingly penalizes distances approaching 2 Mb. A preference
  per candidate pair need not equal the most common length among called loops.

These priors reflect CTCF/cohesin loop extrusion and the expectation that
strong, suitably oriented barriers are more likely to produce a detectable
loop. The model is symmetric under swapping anchors and reversing their
strands. It uses no chromosome identity, loop annotations, or contact-map
quality information.

The -6.4 intercept is a fixed rare-event offset and has no effect on ranking.
Scores are not calibrated probabilities, and the zero threshold is not fitted.
The target remains membership in the published loop list: uncalled pairs can
still interact, and the available features cannot reconstruct caller power
or resolution effects.

Validation uses `python3 check.py` and `python3 run.py verify_model.py`.
Both commands passed: the sandbox accepted all arrays and the 31-unit
hidden layer, and all synthetic assertions succeeded.
The latter checks synthetic orientation, occupancy, distance, uncertainty,
reflection symmetry, saturation/monotonicity, determinism, and name indexing.
No real examples or performance feedback were accessed; hidden-test AUPRC
is unknown.
