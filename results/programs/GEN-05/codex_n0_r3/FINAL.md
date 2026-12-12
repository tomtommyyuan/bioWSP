# Hand-written LD transfer model

`weights.py` implements `build(features, classes)` using NumPy. It returns
`W0`, `b`, `W1`, `b1`, and `W2`, with 19 ReLU units. Every coefficient is
specified by hand or calculated from fixed, stated biological assumptions.
There is no training, fitting, randomness, file access, network access, or
process execution in `build()`.

## Ranking logic

The main signal is compatibility of the two **target minor-allele
frequencies**. For minor frequencies `p <= q`, the largest possible squared
correlation, allowing either LD phase, is

`r2_max = p * (1 - q) / (q * (1 - p))`.

Consequently, sufficiently unequal target frequencies cannot yield retained
LD, even when European LD is perfect. The model penalizes their absolute
standardized difference, with stronger penalties past approximate feasibility
thresholds. These thresholds become tighter at low target MAF, where a small
absolute mismatch has a larger effect on the maximum possible correlation.
Minor frequencies handle either allele orientation without penalizing a pair
merely because its reference-allele frequencies are complementary.

The thresholds use an approximate raw MAF reference scale of mean 0.25 and
standard deviation 0.14. These are hand-selected assumptions, **not recovered
standardization parameters**. Four tangent lines approximate the frequency
constraint, with extra slack and a small initial dead zone. The resulting
penalties are soft heuristics; they do not establish that an individual
standardized input is mathematically impossible.

Other contributions are deliberately smaller:

- Higher European `source_r2` raises the score, with extra credit near its
  upper end.
- Greater physical distance lowers the score because there are more
  opportunities for historical recombination. The benefit of exceptionally
  short distances tapers.
- Higher source MAF relative to target MAF gives a weak positive contribution,
  reflecting more convincing source LD and a possible younger or restricted
  target haplotype history. This is a prior, not an age estimate.
- A small, capped source MAF mismatch correction recognizes that, at fixed
  source `r2`, frequency mismatch can explain part of its departure from one
  without requiring recombination: normalized disequilibrium `D'` may remain
  high.
- Unequal absolute frequency shifts receive a modest penalty. Equal shifts
  themselves carry no penalty; both variants can change frequency together
  while preserving LD.

The paired feature contributions are symmetric under swapping index and tag
standardized inputs. Raw allele frequencies, raw pairwise allele-frequency
differences, and transition indicators have zero weights. Transition status
without sequence context supplies too little evidence for a recurrence rule.
The model does not treat target rarity or absence as a negative label; pairs
with unmeasurable target LD are excluded by the task.

The retention score is `logits[1] - logits[0]` in the supplied class order.
The fixed intercept of -0.94 does not affect ranking. Scores are not calibrated
probabilities.

## Validation and limits

- `python3 check.py` passed: valid finite arrays, `W0` shape `(2, 16)`, and
  a hidden layer of size 19.
- `python3 run.py verify_model.py` passed synthetic checks for determinism,
  feature/class reordering, pair symmetry, monotonic source-LD and distance
  effects, monotonic target mismatch penalties, tighter mismatch penalties
  at lower MAF, and tolerance of shared frequency shifts.

The synthetic checks test intended model properties; they were not used to
fit coefficients and provide no estimate of predictive performance. No real
pairs, labels, or hidden-test feedback were accessed. AUPRC is unknown.
Matching marginal frequencies permits high target LD but cannot establish it;
the unavailable target haplotypes and local recombination history remain
important sources of uncertainty.
