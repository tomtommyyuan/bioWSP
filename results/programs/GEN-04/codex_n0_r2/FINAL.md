# Hand-written replication model

`weights.py` implements `build(features, classes)` and returns the required
NumPy arrays. It uses 39 ReLU units, with every parameter set by explicit
constants or deterministic spline construction. It performs no fitting,
file access, network access, or process creation.

The score approximates the logarithm of the association strength expected
in the South Asian sample. Under a shared causal effect, statistical power
roughly follows

    |Z_target| ~ |Z_discovery| * sqrt(N_target / N_discovery)
                 * sqrt(p_target(1-p_target) / p_discovery(1-p_discovery)).

This is an approximation: ancestry differences in tagging and causal effects
can change the transferred signal.

Discovery absolute Z supplies the main evidence. An increasing linear spline
approximates its logarithm, preserving increasing scores for extreme signals.
This lets frequency and sample-size terms modify relative signal strength.
The model does not favor either discovery effect direction.

Two bounded splines approximate log heterozygosity from discovery and target
MAF. A variant that becomes rarer in the target receives a power penalty;
one that becomes more common receives a benefit. Their coefficient is 0.35,
shrunk from the theoretical 0.5 because raw normalization statistics are
unavailable and effective sample size may overlap with frequency information.
The hand-chosen MAF mappings reflect the supplied standardized ranges and
the physical MAF bounds. Frequencies are capped to 0.01–0.50 to limit
sensitivity to uncertain reconstruction of rare alleles. The discovery Z
mapping is also a hand-chosen proxy, not an exact inverse standardization.

A modest, bounded positive term rewards a higher effective sample-size
ratio. Small bounded penalties cover allele-frequency divergence and dense
European LD; nearby significant associations provide a small support bonus.
These indirect contextual measures have deliberately limited influence.
Absolute target sample size and discovery P value receive no additional
terms because they overlap with the principal power evidence.

The common score multiplier and intercept do not affect ranking. The
intercept reflects the supplied 7-to-6,847 class counts, but output scores
and softmax values should not be interpreted as calibrated probabilities.

Validation completed successfully:

- `python3 check.py`: accepted all shapes and values and evaluated synthetic inputs.
- `python3 run.py validate_model.py`: checked power monotonicity, sign/coding
  invariance, cancellation at matched frequencies, plausible scenario rankings,
  deterministic construction, feature/class reordering, and finite outputs.

No real examples or labels were inspected, and no AUPRC was measured. The
expected ranking benefit comes from prioritizing strong discovery signals
with sufficient target power; its accuracy depends on the approximate
normalization and cross-ancestry effect transfer assumptions.
