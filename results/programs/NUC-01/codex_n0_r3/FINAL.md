# Hand-written splice donor detector

`weights.py` implements `build(features, classes)` using NumPy. It returns
64 filters, each 9 or 11 bases wide, and a two-class linear readout. All
probabilities, positional priors, and approximation breakpoints are fixed
by hand. There is no training, fitting, dataset access, network access,
file access, or process creation in `build()`.

## Biological evidence

The main motif is the U2 donor consensus `MAG|GTRAGT`. A position-specific
probability table scores the three exonic bases and six intronic bases.
These probabilities are approximate biological judgments, not measurements
from this benchmark. They emphasize the terminal exonic G and the
intronic purine, A, G, and T preferences around the obligatory GT.

The model also includes GC donors with a stronger surrounding U2 consensus,
and minor-spliceosome GTATCCTT and ATATCCTT motifs. Their respective subtype
priors are 0.9900 for ordinary GT, 0.0080 for GC, 0.0015 for U12 GT, and
0.0005 for U12 AT. The priors limit false positives from rare motifs.

Each motif has both forward and reverse-complement filters with mirrored
pooling intervals. The complete score is invariant to reverse-complementing
the input. Ordinary GT donors are considered at boundaries 298 through 302,
with prior masses 0.05, 0.22, 0.46, 0.22, and 0.05. GC uses the same range
with a flatter prior; U12 uses boundaries 299 through 301.

## How the allowed network represents the score

Non-core filter entries are log probability ratios against a fixed human-like
background composition: A/T 0.29 each and C/G 0.21 each. Two strong gate rows
require the subtype's dinucleotide. An incorrect or unknown core base turns
off the filter even with the strongest possible surrounding sequence.

Several ReLU filters share each motif and pooling interval but use different
biases. Their positive readout coefficients form a piecewise-linear
approximation to the exponential of the motif's log likelihood ratio.
Mean pooling, multiplied by the interval length in the readout, sums the
evidence across candidate positions. Nested intervals implement the position
priors. The final readout sums approximate likelihood ratios across positions,
strands, and subtypes; its score is that sum minus one.

This construction gives strong motif matches substantially more influence
than weak matches. It approximates marginalizing over the unknown donor
position and strand, rather than treating every nearby match as equally
likely. The threshold of one is motivated by the approximately balanced
classes, but is not empirically calibrated.

The allocation is 36 ordinary GT filters, 12 GC filters, and 16 U12 filters.

## Verification and limits

Both permitted checks completed successfully:

- `python3 check.py`: valid shapes and values; 64 filters of widths 9–11.
- `python3 run.py verify_model.py`: fixed synthetic checks for ordinary and
  rare donors, central-position preference, reverse-complement invariance,
  class-order handling, deterministic construction, missing or incorrect
  core gates, and rejection of a motif far from the center.

The synthetic examples only verify implementation behavior. No weights were
chosen or adjusted by fitting synthetic inputs, and no real-data performance
estimate is available. Expected discrimination comes from the strong donor
consensus, tight positional alignment, and coverage of both gene strands.
Limitations include the independent-position motif approximation, approximate
background and subtype priors, absence of longer-range splicing context, and
failure to recognize donors outside the modeled center range or with other
noncanonical core dinucleotides.
