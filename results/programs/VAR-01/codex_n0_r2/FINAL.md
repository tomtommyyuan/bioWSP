# Hand-written splicing model

`weights.py` implements `build(features, classes)` with 62 convolutional
filters, widths 3–32, and a linear output. Higher output means stronger exon
inclusion. The strong-loss score is the specified difference
`f(natural) - f(variant)`.

All parameters are fixed biological assumptions, written as constants or
computed directly from those constants. The rounded nucleotide preferences
are hand-specified priors, not estimates from a dataset or an imported PWM.
There is no training, fitting, parameter search, or data access. Building the
model uses only NumPy and deterministic arithmetic, with no file reads,
network access, or subprocesses.

The model combines these signals:

- **Donor recognition: 10 filters.** A nine-base template represents
  `CAG|GTRAGT`, including the terminal exon bases and the first six intron
  bases. Non-G bases at donor +1 receive a large penalty. Donor +2 permits
  the uncommon GC junction with a lower score than GT.
- **Acceptor recognition: 10 filters.** A 23-base template combines a
  distributed polypyrimidine tract, a preference for Y immediately before
  AG, strong AG requirements, and weaker preferences in the first exon
  bases. Individual tract substitutions carry less weight than loss of AG.
- **Boundary searches.** Both site templates scan the possible boundary
  locations. Each combines a global maximum with maxima in four smaller
  disjoint intervals, so a competing sequence elsewhere does not completely
  hide damage to the intended site. Subtracting a smaller, higher-threshold
  activation gently reduces the marginal benefit of exceptionally strong
  sites while keeping the site-strength function increasing.
- **Branchpoint support: 3 filters.** Weak supplementary templates couple
  a YTNAY branchpoint motif to an acceptor at three distances that fit within
  the allowed 32-base width.
- **Internal competing sites: 4 filters.** Strong donor or acceptor motifs
  in the central exon region lower inclusion strength. Creating such a
  candidate therefore raises the predicted strong-loss score.
- **Exonic regulation: 30 filters.** Six enhancer motif families and four
  silencer motif families contribute small weighted occurrence counts.
  These represent purine-rich/SR-protein enhancer preferences and hnRNP A1,
  G-run, PTBP, and UG-rich silencer preferences. Three nested windows give
  central occurrences more weight than occurrences near uncertain exon
  boundaries. Mean pooling is multiplied by the number of scanned positions
  to count overlapping motif occurrences.
- **Intronic regulation: 5 filters.** Modest positional contributions encode
  downstream RBFOX and G-run support, upstream RBFOX repression, and nearby
  hnRNP A1 repression in regions outside the possible exon.

This prioritizes destruction of essential splice-site signals, followed by
loss of surrounding splice-site support or creation of strong internal
competitors. Regulatory motif changes receive smaller scores because their
effects depend strongly on context. The natural-minus-variant calculation
cancels sequence features unaffected by the substitution and makes enhancer
loss and silencer gain point in the damaging direction.

The architecture cannot infer an exact exon annotation, model RNA structure,
couple arbitrarily distant signals, or reliably distinguish every real site
from a decoy. Regulatory motifs are approximate and protein effects are
context dependent. Branchpoint coverage is necessarily incomplete. The
output is an uncalibrated ranking score, not a PSI or probability estimate.

Validation completed successfully:

- `python3 check.py`: `CHECK OK`, 62 filters, widths 3–32.
- `python3 run.py verify_synthetic.py`: deterministic construction, finite
  weights, valid shapes and scanning ranges, unchanged-pair cancellation,
  expected loss directions across five boundary placements, residual GC
  donor recognition, and exact motif counting all passed. Whole-model
  examples of enhancer loss, silencer gain, and internal donor creation
  also had the expected sign.

Synthetic probes were used only for implementation checks; they did not
select or fit any parameters. No real data or scoring feedback was used.
AUPRC, AUROC, sensitivity, and specificity remain unknown until evaluation.
