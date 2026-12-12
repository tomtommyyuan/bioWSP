# Hand-written insulation-boundary model

`weights.py` implements `build(features, classes)` using NumPy and fixed,
hand-chosen constants. It returns the required two-class affine model plus
31 ReLU units. Feature and class positions are looked up by name. The
`strong_boundary` logit contains the heuristic score; the other logit is zero.

The dominant evidence is nearby CTCF and RAD21 binding. Peak densities are
converted to approximate counts in a 50 kb window. CTCF signal is expressed in
units of 150 and RAD21 signal in units of 75, reflecting their different raw
scales in the task description. Counts and signals receive separate rewards
with diminishing returns and eventual saturation. Thus multiple binding sites
remain useful evidence, while an extreme signal cannot grow without limit.

Three bounded joint-occupancy terms reward CTCF and RAD21 together at increasing
evidence thresholds. Each uses
`relu(u + v - t) - relu(u - t) - relu(v - t)` for nonnegative occupancy evidence
`u` and `v`. This term is zero when either protein is absent, increases
monotonically with either input, and is bounded by `t`. CTCF can impede cohesin
extrusion, so joint occupancy and binding-site clusters are plausible evidence
of persistent insulation.

Broader occupancy supplies smaller, capped supporting rewards. Broad signal
sums are divided by four before comparison with local signal, accounting for
the windows' different spans; densities already account for window size. A
modest, capped reward for positive local-minus-broad evidence favors focal
binding. Motif densities add at most 0.38 score units altogether because motif
occurrences do not establish occupancy or functional insulation. Measured
zeros remain zeros. No missing-value substitution or standardization is used.

All coefficients, breakpoints, and signal reference scales were specified by
hand. There is no training, optimization, external access, randomness, or
data-dependent parameter selection. The zero intercept is arbitrary because
only ranking matters; the scores are not calibrated probabilities.

`python3 check.py` passed the supplied structural checks.
`python3 run.py smoke_model.py` also passed, checking deterministic construction,
name-based feature/class ordering, finite and bounded synthetic scores, and
the intended joint-occupancy behavior.
Synthetic examples provide no estimate of AUPRC. No real examples or scoring
feedback are available. Aggregate windows cannot establish precise binding
colocation, motif orientation, or insulation at an individual 5 kb bin, so
these remain limitations of the model.
