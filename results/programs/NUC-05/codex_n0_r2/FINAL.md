The final model is in `weights.py`. It uses 47 hand-specified convolutional
filters and a linear output. Every weight is a fixed constant or a deterministic
encoding of a written motif. It does not train, read data, or estimate parameters.

The strongest evidence is GC and CpG enrichment, measured over the full window
and with additional weight on the first 80 bases. That initial region contains
the annotated promoter core for either gene orientation. Local 32-base GC
features reward sustained enrichment, with a capped extra contribution above
75% GC. A small GpC correction and paired-CpG features provide additional
information about CpG retention and clustering.

Weaker evidence comes from consensus approximations for SP1, ETS/GABP, E2F,
NRF1, CREB, USF, NF-Y, YY1, and SP/KLF binding sites. Both motif orientations
are included, without duplicating palindromes. Small initiator contributions
use the supplied TSS coordinates: 49 for plus-strand promoters and 10 for
minus-strand promoters. TATA-like matches receive a small penalty only at
plausible upstream positions. Long GC-rich simple repeats and two Alu
signatures receive penalties to reduce compositional false positives.

The biological expectation is that many human TATA-less promoters overlap
CpG islands and contain binding sites for these transcription factors. These
are sequence proxies: the model cannot measure methylation, chromatin
accessibility, histone marks, or transcription. CpG-poor promoters may be
missed, and nonpromoter CpG islands may score highly. Consensus motifs and
repeat penalties are deliberately modest relative to composition evidence.

The intercept is a heuristic classification threshold and does not affect
AUROC. No predictive performance or calibration can be established without
labeled data; none is available or used here.

Validation: `python3 check.py` passed, confirming 47 filters with widths from
1 to 32 and successful execution on the checker's random synthetic inputs.
The weights were not adjusted using those inputs or their predictions.
