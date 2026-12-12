The final model is `weights.py`. Its `build(features, classes)` returns NumPy
arrays for the specified architecture with 44 ReLU units. All coefficients and
thresholds are hand-written; the only supplied numerical summaries used are the
standardized medians, mask levels, and visit prevalence in TASK.md. No training,
fitting, real-data access, or performance feedback is used.

Each recorded location supplies evidence from increased 120–400 Hz power, some
400–800 Hz power, reduced 20–60 Hz power, and a less peaked envelope. Entropy,
zero crossings, and cardiac periodicity have small supporting weights. The
120–400 Hz bands receive the largest positive weights because turbulent flow
often adds energy above the dominant low-frequency heart sounds. The 60–120 Hz
band receives only a small negative weight because it can also contain murmurs.

The model combines mild signed evidence across locations with a stronger,
bounded positive contribution from a convincing individual location. This lets
a focal murmur matter even when other locations sound unremarkable. A smaller
spectral-only contribution retains evidence for murmurs with peaked envelopes.
Small capped penalties address exceptionally impulsive envelopes and upper-band
energy that is disproportionate to mid-band energy. All locations have the same
evidence weights; their different supplied medians and masks are accounted for.

Mask-dependent shifts turn off the units for an absent location with its
median-imputed summaries. Median-valued recorded locations are also neutral.
Bounded contributions limit the influence of extreme signals. The intercept
uses the stated visit odds, 123/409; it does not affect ranking and does not make
the scores calibrated patient-level probabilities.

The physiological rationale supports this ranking heuristic, but neither its
test AUPRC nor its superiority to simpler models can be established without
data. Frequency summaries cannot reliably distinguish every murmur from noise,
and some low-frequency or quiet murmurs may be missed. Patient identifiers are
not inputs, so the model scores each visit independently; patient-equal weights
belong to the external evaluation.

Both `python3 check.py` and `python3 run.py verify_model.py` passed. The provided
checker accepted all array shapes and values. The synthetic checks cover missing-location
neutrality, focal murmur evidence, an impulsive artifact, saturation, name-based
feature/class indexing, and deterministic construction. It performs no fitting.
