# Final model

`weights.py` implements `build(features, classes)` with NumPy arrays for the
specified linear term and a single hidden layer of 26 ReLU units. Every weight
is hand-specified or computed from hand-specified constants and the published
feature summaries. There is no training, optimizer, regression, data access,
network access, process creation, or randomness inside `build()`.

The central predictor is the African minor-allele frequency gap. For minor
frequencies `p <= q <= 0.5`, the maximum attainable squared correlation is
`p*(1-q)/(q*(1-p))`. Thus, unequal marginal frequencies can rule out strong LD,
although matching frequencies cannot establish it. Using minor frequencies
also accommodates opposite allele coding and either LD phase.

The model penalizes the absolute target MAF gap and adds progressively stronger
hinges for approximate frequency ceilings of 0.95, 0.90, and 0.80. Tangent
approximations to `-log(ceiling)*m*(1-m)` at MAFs 0.03, 0.10, and 0.30 make a
given gap more consequential among rare alleles. The rare-allele tangent has
half weight. The index and tag scales are approximately aligned using their
published percentile spans. Target raw MAF is approximated with mean 0.255 and
standard deviation 0.145; these are assumptions, not recovered scaler values.
These hinges are soft ranking penalties, not exact feasibility tests.

Higher European r-squared increases the score, with additional credit near
perfect LD. A modest source MAF-gap correction recognizes that unequal source
frequencies can reduce source r-squared even when D-prime is one. Distance
penalties flatten for very close variants and steepen for distant variants,
reflecting accumulated recombination. Small linear terms penalize population
frequency shifts and target alternate-allele frequency differences. Transition
indicators receive zero weight because they provide no direct evidence of
shared haplotypes.

# Development evaluations

All 10 permitted evaluations were used. Each evaluated a manually specified
biological hypothesis; only aggregate evaluation output was observed.

| Call | Candidate | AUPRC | AUROC | Predicted retained |
|---:|---|---:|---:|---:|
| 1 | Linear alternate-frequency, source LD, and distance prior | 0.7019 | 0.8251 | 39.3% |
| 2 | Replace dominant alternate-frequency penalty with absolute target MAF gap | 0.8310 | 0.9246 | 11.7% |
| 3 | Add frequency-dependent 0.80 ceiling penalties | 0.8584 | 0.9431 | 11.6% |
| 4 | Add modest source MAF-gap credit | 0.8670 | 0.9498 | 12.7% |
| 5 | Add target 0.95 and 0.90 ceiling penalties | 0.8892 | 0.9596 | 11.7% |
| 6 | Add nonlinear distance penalties | 0.8893 | 0.9586 | 8.2% |
| 7 | Try stronger frequency-dependent source correction | 0.8873 | 0.9589 | 9.0% |
| 8 | Revert call 7; add near-perfect source LD credit | 0.8924 | 0.9591 | 10.7% |
| 9 | Use target scaling consistent with approximately 0.01–0.50 MAF | 0.8957 | 0.9606 | 10.5% |
| 10 | Add half-weight rare-allele tangent; **final model** | **0.8974** | **0.9615** | **10.3%** |

Each call used 18,308 development pairs, including 5,323 retained pairs. The
final model was selected by development AUPRC. Its reported weights.py SHA-256
prefix is `19a4fb1e11b0`. Hidden-test performance has not been measured.

# Validation and limitations

`python3 check.py` passed for every evaluated candidate, including the final
model. `python3 run.py verify_model.py` checks deterministic construction,
finite arrays, feature/class name reordering, symmetry of the target MAF-gap
effect, a stronger mismatch penalty for rare alleles, and monotone effects of
source LD and distance using constructed inputs only.

The output is a ranking score, not a calibrated probability. The fixed logit
intercept was not calibrated, so the 10.3% predicted-retained fraction is not
an estimate of prevalence. Marginal allele frequencies do not reveal African
haplotypes, and physical distance does not capture local recombination rates.
The approximate standardization and selection among 10 development candidates
also limit certainty about performance at unseen loci.
