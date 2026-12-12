# Hand-written splice donor detector

`weights.py` implements `build(features, classes)` using numpy and fixed
constants. It returns 64 max-pooled filters of width 8 or 9, a `(2, 64)` output
matrix, and two output biases. It performs no file access, network access,
process execution, training, or fitting.

## Biological signal

The main detector recognizes the mammalian donor consensus `MAG|GTRAGT`, where
`M` means A/C and `R` means A/G. Its hand-written position probabilities reward
the exonic AG, the intronic purine at +3, and the preferred A, G, and T at
subsequent positions. They are qualitative approximations to known donor
preferences, not estimates from benchmark data. Background probabilities are
fixed at A/T = 0.29 and C/G = 0.21.

Two smaller components recognize GC donors with stronger surrounding consensus
and the distinctive U12-type intronic motif `[AG]TATCCTT`. Their fixed mixture
weights are 0.008 and 0.002; the main GT component has weight 0.990. These are
rough biological priors, not measured frequencies in the hidden set.

Every motif has a reverse-complement partner with an exactly reflected pooling
range. Consequently, reverse-complementing the entire window preserves its
score, apart from numerical roundoff.

## Position and score

The main pooling band allows the core dinucleotide to start at zero-based
positions 298, 299, or 300. It receives 85% of the GT component's location
weight. A second band spanning starts 296 through 302 receives 15%, allowing
small centering offsets. Rare donor components use the main band only.

Each convolution computes a local log likelihood ratio. Large fixed core-base
bonuses and a cancelling bias ensure that a missing or mismatched defining
core base disables that candidate, even if every flanking base is favorable.
An N at a core position cannot masquerade as a match; other Ns contribute
neutral log evidence.

Multiple ReLU thresholds implement a monotone, piecewise-linear approximation
to exponentiation. This lets the output combine evidence from both strands
and donor types while emphasizing strong motifs. Coefficients come directly
from secant slopes between fixed exponential-function knots. The allocation
is 48 GT filters, 12 GC filters, and 4 U12 filters.

Pooling takes the strongest candidate within each band, approximating a sum
over possible positions. Contributions are normalized by the number of
candidate positions and strands. The final score is this approximate
likelihood ratio minus one. The intercept is a fixed balanced-class decision
rule; the score is not a calibrated probability.

## Why it should help

A real donor usually has both a defining dinucleotide near the center and a
recognizable surrounding motif. Requiring these together should distinguish
many annotated donors from genomic background. Strand symmetry accommodates
the reference-strand input convention, and restricted pooling avoids treating
a convincing motif far from the center as the target donor.

The model does not capture all dependencies among motif positions or distant
splicing regulation. Very atypical donors and larger centering offsets can be
missed. Its hidden-set AUROC and other metrics remain unknown.

## Validation

- `python3 check.py` passed: 64 filters, widths 8–9, valid model output.
- `python3 run.py verify_model.py` passed checks for shapes, determinism,
  finite arithmetic, reverse-complement symmetry, core gating, and position
  dependence.
- Hand-constructed canonical, GC, and U12 examples scored positive; broken
  cores, all-N inputs, and a donor placed 20 bp off center scored negative.
- Synthetic inputs were used only for correctness checks. No weights,
  probabilities, thresholds, or priors were fitted or selected using them.
