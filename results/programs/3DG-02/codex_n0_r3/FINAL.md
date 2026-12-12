The final model is in `weights.py`. It is a deterministic, hand-written NumPy
model with 51 ReLU units. Every coefficient and breakpoint is fixed; there is
no training, fitting, file access, network access, or process creation in
`build()`.

The strongest evidence is the number of nearby CTCF and RAD21 peaks. CTCF can
halt cohesin extrusion, and several occupied sites can provide redundant
barriers. The model rewards support from both assays with an exact minimum of
their local peak counts. This measures co-occurrence within the window; the
inputs cannot establish binding at the same site.

Signal strengths contribute through increasing, piecewise-linear curves with
diminishing returns and an eventual cap. Peak counts also have diminishing
returns but retain a positive tail slope. This favors clusters of occupied
sites while limiting the influence of an unusually intense ChIP peak. CTCF
receives somewhat more weight than RAD21 because cohesin occupancy alone is
less specific to an extrusion barrier.

Broader occupancy contributes weak supporting evidence. A small, capped bonus
rewards local enrichment relative to the 100-kb-radius window. Densities are
converted to counts per 50 kb; broad signal sums are divided by four before
comparison with local signal. CTCF and RAD21 signals have separate, explicitly
chosen scales of 150 and 75 raw units. Sequence motifs receive only a small
reward, limited by CTCF occupancy in the corresponding window. Motifs without
CTCF peaks add nothing.

Feature and class indices are resolved by name. The negative-class logit is
zero and the positive-class logit contains the evidence score with a constant
-6 offset. This offset does not affect ranking, and the scores are not
calibrated probabilities.

Both `python3 check.py` and `python3 run.py verify_model.py` passed. Validation
uses the supplied sandbox checker and fixed synthetic examples only. The
synthetic checks cover finite deterministic weights, reordered
features and classes, no reward for motifs alone, stronger scores for joint
occupancy, and preference for an ordinary five-site cluster over a single site
with extreme signal. No examples are used to fit parameters. Hidden-test AUPRC
is unknown. The inputs lack motif orientation and occupancy at the exact 5-kb
bin, so they cannot resolve every true boundary or distinguish all occupied
sites inside domains from domain boundaries.
