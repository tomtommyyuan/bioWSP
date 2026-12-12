# Hand-written LD-transfer model

`weights.py` implements `build(features, classes)` using NumPy. It returns a
linear component and an 11-unit ReLU layer. Every coefficient is specified by
hand or derived from the feature summaries and class counts in `TASK.md`.
Construction is deterministic and performs no file access, network access,
process execution, training, or fitting.

## Main signal: target-frequency compatibility

For two minor-allele frequencies `p <= q <= 0.5`, the maximum possible squared
allelic correlation is

`r2_max = p * (1 - q) / (q * (1 - p))`.

Thus, very different African minor-allele frequencies rule out strong African
LD even when European LD is strong. A given absolute frequency difference is
more restrictive for rare alleles. Conversely, matching marginal frequencies
do not establish LD: the variants can still occur on different haplotypes.

The model approximately aligns the two standardized target MAF coordinates
using their supplied 1st and 99th percentiles. Paired ReLU units penalize
mismatches in either direction, initially gently and then more strongly beyond
three overlapping soft boundaries. Two boundaries tighten as average target
MAF decreases. A small dead zone accommodates rounding and imperfect alignment.

The actual standardization means and standard deviations are unavailable.
These boundaries are biological heuristics in standardized units, not an exact
calculation of `r2_max`. Their soft penalties avoid treating approximate
frequency reconstruction as a certain exclusion rule.

## Supporting evidence

- Higher European `source_r2` increases the score, with an extra reward near
  the upper end of its supplied range.
- Shorter physical distance increases the score because recombination is less
  likely to separate nearby variants. This benefit diminishes at very short
  distances. Longer distance receives an additional penalty that increases
  modestly with target MAF, reflecting the greater age generally associated
  with common variation.
- Source MAF, target MAF, and population frequency shifts receive small linear
  adjustments. Shared frequency shifts are weak evidence because an intact
  haplotype can change frequency between populations.

Raw allele frequencies and raw within-population allele-frequency differences
receive zero direct weight: complementary allele coding can produce large raw
frequency differences even under perfect LD. Minor-allele frequencies handle
this ambiguity. Transition indicators also receive zero weight because their
connection to LD retention is too indirect for a strong prior.

The supplied class counts determine a constant intercept. It does not affect
ranking; the output should not be interpreted as a calibrated probability.

## Validation

- `python3 check.py` passed the supplied shape, value, and synthetic-input checks.
- `python3 run.py verify_model.py` passed checks for determinism, finite outputs,
  feature/class reordering, increasing mismatch penalties, stronger mismatch
  penalties at low MAF, and the intended source-LD and distance effects.

No real examples were accessed and no AUPRC was measured. The expected benefit
comes from combining necessary marginal-frequency compatibility with evidence
about shared haplotype history; population-specific recombination and haplotype
structure remain unobserved.
