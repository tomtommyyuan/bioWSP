The final model is in `weights.py`. It implements `build(features, classes)`
using NumPy, a linear path, and 20 hand-written ReLU units. It is deterministic
and does not read files, access the network, start processes, or fit weights.

The main signal is whether the African marginal allele frequencies are
compatible with strong LD. For minor-allele frequencies p <= q, the maximum
possible r-squared over either haplotype phase is
`p * (1 - q) / (q * (1 - p))`. Thus, matching frequencies are necessary, and
the same absolute mismatch is more restrictive for rarer alleles. The model
penalizes minor-frequency differences and adds steeper penalties beyond an
approximate frequency-dependent boundary for r-squared >= 0.8. Three linear
tangents implement that boundary within the permitted single hidden layer.
The penalty starts steeply and then becomes gentler to accommodate uncertainty.

The frequency coordinates use the supplied percentile summaries and assumed
1st/99th percentile anchors of 0.015/0.495. These are approximate biological
coordinates, not known training standardization parameters. The boundary has
some slack; it is a ranking signal rather than an exact exclusion rule.

Stronger European LD raises the score, with extra support near perfect LD.
Shorter physical distance raises it because recombination is less likely to
separate close variants. Unequal cross-population frequency shifts lower the
score more than shared shifts. A weaker check penalizes a large African
alternate-frequency gap when the European gap is small, while relaxing the
penalty for pairs with complementary European frequencies. Raw alternate
frequency and transition status have no independent directional effects.

These rules should enrich high scores for compatible, nearby pairs with strong
source evidence. Marginal frequencies cannot establish African haplotype
co-occurrence, so compatible pairs can still fail to retain LD. Scores are not
calibrated probabilities. No real data or evaluation feedback was used, and
hidden-test AUPRC is unknown.

Validation passed: `python3 check.py` checked the interface and synthetic execution;
`python3 run.py model_checks.py` checked determinism, name-based input/output
ordering, frequency symmetry, and the intended biological ranking directions
on manually constructed inputs. Neither script trains or tunes the model.
