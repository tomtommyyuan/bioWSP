# Hand-written splice donor detector

`weights.py` exports `build(features, classes)` and constructs 64 deterministic
NumPy convolutional filters. No weights are trained or fitted. The builder does
not read files, access the network, or start processes.

The main motif spans three exonic bases and six intronic bases around the human
donor consensus `MAG|GTRAGT`. Its hand-specified pseudo-probabilities emphasize
the nearly obligatory intronic GT, the last exonic G, and the downstream A/G
preferences. GC donors receive a lower prior through the second intronic
position. A separate, low-prior `RTATCCTT` intronic motif covers rare U12-type
donors, including AT donors. These numbers express biological expectations,
not measured frequencies from the hidden data.

Each motif becomes a log-odds matrix against an approximate, strand-symmetric
human background with A/T probability 0.29 and C/G probability 0.21. The model
includes both the matrix and its reverse complement. Pooling coordinates
account for the different lengths of the exonic and intronic parts. The entire
score is invariant under reverse-complementing a 600-base input.

Most positional weight covers boundaries at 299, 300, and 301 in zero-based
interbase coordinates. A smaller component extends the main motif search to
297 through 303. A forward boundary at 300 places the first intronic base at
index 300; its reverse-strand counterpart places that base at index 299.

Multiple ReLU thresholds of each motif score implement a piecewise-linear
approximation to its likelihood ratio. Max pooling selects the strongest
candidate within each positional band, and the output adds evidence across
strands, bands, and donor types. This approximates a mixture over possible
donor locations while allowing one strong match to dominate. The common motif
uses 48 filters and the rare motif uses 16. Scores use a fixed positive scale
and an approximate equal-prior likelihood-ratio threshold at zero; they are
not calibrated probabilities.

The expected discrimination comes from requiring a donor-like sequence at the
annotated central location, including several flanking preferences beyond GT.
Both genomic orientations are covered equally. The model cannot capture all
dependencies between donor positions, distant splicing context, or unusual
noncanonical donors. Hidden-test AUROC is unknown: there is no real-data
feedback, and synthetic checks only establish implementation sanity.

Both validation commands passed: `python3 check.py` and
`python3 run.py verify_synthetic.py`. The latter checks deterministic weights,
valid filter bounds, reverse-complement symmetry, central motif recognition,
core disruption, GC and U12 examples, and reduced evidence for displaced
motifs. It performs no fitting or parameter selection.
