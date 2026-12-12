# Hand-written splice acceptor detector

`weights.py` implements `build(features, classes)` using NumPy. It returns 64
fixed convolution filters, two output rows, and two intercepts. Filter widths
range from 2 to 32 bases. Every filter uses maximum pooling over a small,
explicit interval near the center of the 600-base input.

All numbers are hand-specified constants or deterministic transformations of
those constants. There is no training, fitting, data access, network access,
process creation, or randomness in `build()`.

## Sequence evidence

The first exonic base defines boundary coordinate zero; the canonical intronic
AG lies at relative positions -2 and -1. The model combines:

| Filters, including both strands | Evidence |
| --- | --- |
| 6 | Exact AG at three overlapping central pooling intervals |
| 18 | AG-gated context scores spanning 14, 23, or 32 bases |
| 22 | Weak AG-gated branch-point support at 11 upstream distances |
| 18 | Small penalties for an additional AG 3–11 bases before the candidate AG |

Context filters use hand-chosen nucleotide probabilities converted to log odds
against a uniform background. They favor an upstream C/T-rich tract, C at
position -3, and, more weakly, G at the first exonic position. Three context
lengths accommodate variation in tract extent. A bounded gate guarantees that
neither favorable flanks nor an unknown core base can compensate for a missing
canonical A or G.

The main pooling interval covers first-exon coordinates 298–302, inclusive.
It contributes 70% of each core/context component. A narrower 299–301 interval
contributes 25%, and a broader 295–305 interval contributes 5%. These overlapping
components favor accurate centering while allowing small coordinate offsets.

Branch-point filters look for a simplified YTNAY motif, with its branch A
18–28 bases before the boundary. Their contribution is deliberately small;
absent branch-point evidence receives no penalty. Nearby upstream AG pairs
receive a modest penalty because they may compete with the candidate acceptor.

Every feature has an equal-weight reverse-complement partner, including its
reflected pooling interval. Thus the score is invariant under reverse
complementation, up to floating-point rounding, and supports both gene strands.

The `no_acceptor` logit is zero. The `acceptor` logit sums the feature evidence
and subtracts 6.0. This intercept is an uncalibrated, hand-chosen classification
threshold; it does not affect AUROC.

## Why it should help

Human acceptors usually combine a terminal intronic AG with an upstream
pyrimidine tract and characteristic local sequence preferences. Requiring
these signals together near the window center should distinguish annotated
acceptors from many incidental genomic AG motifs. Strand symmetry is necessary
because the inputs retain the reference genome's forward orientation.

The principal limitations are noncanonical acceptors, unusually weak or distant
tracts, branch points outside the kernel's reach, and unknown negative-example
composition. The nucleotide priors, feature weights, and decision threshold
have not been calibrated on benchmark data. No hidden-test performance is
claimed.

## Validation

Both allowed checks completed successfully:

- `python3 check.py`: reported `CHECK OK`, with 64 filters and widths 2–32.
- `python3 run.py synthetic_checks.py`: verified dimensions and pooling bounds,
  determinism, strand symmetry, exact AG gating even under maximally favorable
  flanks, and expected ordering of manually constructed sequences.

The constructed centered acceptor scored 13.504640. Replacing its AG with CC
scored -3.257912; replacing its pyrimidine tract with a purine-rich tract scored
-0.763117. The periodic background, a distant acceptor outside the pooling
intervals, and an all-unknown window each scored -6.0. These are implementation
sanity checks, not performance estimates. No parameters were fitted or changed
in response to their results.
