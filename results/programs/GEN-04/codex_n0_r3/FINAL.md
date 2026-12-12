The final model is `weights.py`. All weights follow fixed, hand-written rules;
there is no training, fitting, data access, or randomization. It uses 44 ReLU
units to represent piecewise linear functions of individual features.

The ranking approximates the logarithm of expected South Asian signal strength:

`log(|Z_EUR|) + 0.5 log(N_SAS/N_EUR) + 0.5 log(h_SAS/h_EUR) + portability`,

where `h = p(1-p)` is allele-frequency information. With shared causal effects,
larger expected target signal should increase the probability of crossing the
strict replication threshold in the discovery direction.

Discovery absolute Z provides the main evidence. Its log transform allows
frequency and sample-size corrections to act approximately multiplicatively.
Since the original standardization parameters are unavailable, the discovery
Z and MAF scales are explicit approximations motivated by the supplied
percentiles and the genome-wide discovery threshold. MAF corrections use a
small frequency offset and bounded tails to limit sensitivity to uncertain
rare-allele reconstruction. The sample-size ratio receives a modest positive
weight because its original scale is also unknown.

Large ancestry frequency differences and extensive European LD tagging receive
small, capped penalties for possible changes in how a lead tags a causal
variant. These are weak priors, not measurements of target LD. Signed effects,
trait-dependent effect units, redundant significance features, target count
already represented in the sample-size ratio, locus density, lead distance,
and substitution type receive zero weight.

Only ranking is intended; these logits are not calibrated replication
probabilities. Actual AUPRC cannot be estimated without labeled evaluation
data. In particular, the unknown original feature scales and unobserved
cross-ancestry LD limit this approximation.

Validation passed with the supplied `python3 check.py` and synthetic checks in
`python3 run.py validate_model.py`. The synthetic checks verify expected
monotonicity, cancellation at matched reconstructed frequencies, input/class
ordering, unused-input invariance, and determinism; they do not fit weights or
measure predictive performance.
