The final model is `weights.py`. It contains 59 hand-specified convolutional
filters, implemented with NumPy. `build(features, classes)` is deterministic
and performs no file access, network access, process execution, or training.

The largest positive contributions describe the donor's `MAG|GTRAGT`
preferences and the acceptor's pyrimidine tract ending in `YAG`. Their search
windows cover all boundary positions implied by the input's intron lengths.
Canonical dinucleotide mismatches receive large penalties; GC donors remain
possible. Individual tract-base contributions are attenuated because tract
recognition is distributed over many bases. Short and long acceptor filters
accommodate different tract lengths.
Max pooling finds strong candidate boundaries. Smaller thresholded sums and
regional maxima reduce masking when an unchanged competing site is present.

Weaker filters recognize acceptor-anchored branch-point candidates, exon
enhancer motifs, and repressor motifs. Enhancer evidence receives extra weight
in the interval guaranteed to be exonic. Intronic regulatory motifs use
separate windows. Strong candidate splice sites in positions that cannot be
the correct boundary receive small competition penalties. Mean pooling with
an explicitly scaled readout counts regulatory motif occurrences, so losing
one occurrence can matter even when another remains.

Higher scores mean stronger exon inclusion. Thus the required natural-minus-
variant score prioritizes disruption of established splice signals, loss of
enhancers, and creation of repressors or strong competing sites. All numerical
preferences and coefficients are qualitative biological priors, not fitted
frequencies or assay-derived estimates.

Validation passed with `python3 check.py` and
`python3 run.py synthetic_checks.py`. The latter checks
shapes, finiteness, deterministic construction, and intended score directions
at five boundary placements, including 18- and 99-base exons. These checks
do not estimate AUPRC, AUROC, sensitivity, or specificity. No real data or
performance feedback was used. Limitations include imperfect boundary
identification, context-dependent regulatory effects, branch points outside
the 32-base receptive field, and no explicit interaction between the two
splice boundaries.
