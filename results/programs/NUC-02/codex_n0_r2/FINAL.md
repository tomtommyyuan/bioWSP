# Hand-written splice acceptor model

`weights.py` provides the required deterministic NumPy `build(features, classes)`
function. It returns 62 filters, each at most 30 bases wide, and a two-class
linear output. It reads no files, starts no processes, and uses no network,
training data, fitted parameters, or randomness.

The main filters recognize the canonical intronic **AG**, the preference for
**C/T immediately before AG**, an upstream **pyrimidine-rich tract**, and the
weaker preference for **G at the first exonic base**. Their weights are log
ratios of explicitly hand-specified motif probabilities to an approximate
human genomic background. A large canonical-base reward and compensating bias
make both A and G necessary for these filters to activate; unknown bases do
not satisfy that requirement.

Three tract lengths cover extended, intermediate, and compact acceptors, with
respective mixture weights 0.60, 0.30, and 0.10. Most positional weight goes to
boundaries at positions 299–301, with a smaller allowance for 297–303, using
zero-based positions for the first exonic base in the forward orientation.
Every filter has an exactly mirrored reverse-complement counterpart, so the
final score is unchanged by reverse-complementing the input.

Five ReLU thresholds per motif implement a convex evidence transform whose
coefficients are derived analytically from an exponential curve. This helps
a strong site outweigh several weak matches when combining tract lengths
and orientations. Two tiny ungated composition terms break low-evidence ties.
The positive-class intercept is -1; it is a heuristic decision threshold,
not a calibrated probability threshold.

These features should distinguish annotated acceptors from background because
they require the splice dinucleotide, its surrounding sequence context, and
its central location together. Likely limitations include unusual or
noncanonical acceptors, weak pyrimidine tracts, and cryptic genomic sites with
convincing acceptor-like sequence. Branch-point motifs are omitted because
their variable spacing and weak human consensus are difficult to represent
reliably within these short filters.

Validation uses only the supplied structural checker and `sanity.py`, which
checks deterministic construction, reverse-complement symmetry, handling of
unknown bases, canonical-motif disruption, and positional preference on
constructed sequences. No weights are fitted to those sequences. No real
benchmark data or hidden-test feedback is available, so AUROC and calibrated
accuracy cannot be claimed.

Completed checks:

- `python3 check.py`: passed; 62 filters with widths 12–30.
- `python3 run.py sanity.py`: passed all constructed-input assertions.
