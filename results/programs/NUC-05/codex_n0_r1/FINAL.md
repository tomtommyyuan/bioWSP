# Hand-written TATA-less promoter detector

`weights.py` implements `build(features, classes)` using NumPy and 48 filters
of widths 1 through 32. Every weight
is specified by a fixed rule or constant; the model reads no files, uses no
network or processes, and performs no training or parameter fitting.

The score is dominated by CpG frequency and GC enrichment, measured across
the 300-base window and more strongly near its first 80 bases. Many human
TATA-less promoters occupy CpG islands, where CpG depletion is weaker than
in the surrounding genome. A smaller negative GpC-frequency term provides
a composition-matched comparison. Local GC-content hinges and bounded
bonuses for nearby CpGs capture enrichment at more than one scale.

Smaller bonuses recognize proximal SP1, ETS/GABP, NRF1, E-box, CREB, AP-2,
NF-Y, YY1, E2F, and KLF motifs on both strands. Initiator motifs are placed
around the stated forward TSS at position 49 and reverse TSS at position
10, with two bases of positional tolerance. Weak initiation-transition
bonuses use the corresponding exact positions. Alu-fragment and
low-complexity penalties reduce some predictable GC-rich false positives.

The output is a ranking score, not a probability. Its fixed intercept of
-2.8 supplies an uncalibrated classification threshold and does not change
AUROC. CpG-poor promoters and nonpromoter CpG islands remain important
limitations; motif presence alone does not establish promoter activity,
and sequence cannot directly measure chromatin state.

Validation uses `python3 check.py` and
`python3 run.py validate_model.py`. The latter checks deterministic builds,
filter dimensions and pooling intervals, finite outputs on synthetic
sequences, exact composition/dinucleotide calculations, class ordering,
and both initiator coordinates. Both checks passed. Synthetic examples are
implementation checks only; no weights were changed after these checks or
fitted to their outputs. Uniform random DNA lacks human genomic CpG
depletion, so positive scores on such inputs are not a specificity estimate.
No real-data performance or hidden-test AUROC is available.
