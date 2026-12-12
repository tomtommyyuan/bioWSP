# Hand-written H3K36me3 sequence model

`weights.py` implements `build(features, classes)` with 32 fixed convolutional
filters, widths 1–32, and two symmetric output logits. No weights were trained,
fitted, or selected using data. Construction uses only NumPy, fixed constants,
and the supplied class names; it performs no file access, networking, or process
creation.

The score combines these sequence proxies:

| Filters | Feature | Contribution to the score |
| --- | --- | --- |
| 1 | Whole-window GC fraction | Main positive signal, coefficient +8 |
| 1 | Maximum 32-bp GC fraction above 20/32 | Small positive signal for a GC-rich patch |
| 1 | CpG frequency | Modest negative term, coefficient −8 |
| 9 | Pairs of CpGs separated by 0–8 arbitrary bases | Penalize locally dense CpGs; coefficient −16 per frequency |
| 16 | Exact 12-bp mono- and dinucleotide repeats, including every phase | Penalize repeat extent; coefficient −6 per frequency |
| 2 | Splice donor consensus and its reverse complement | Weak positive evidence, at most +0.35 per strand |
| 2 | Pyrimidine tract plus splice acceptor consensus, on both strands | Weak positive evidence, at most +0.20 per strand |

H3K36me3 is deposited during transcription elongation and is enriched in active
gene bodies. GC composition and splice signals can therefore provide indirect
sequence evidence. CpG-dense promoters have a different chromatin context from
gene bodies, motivating a correction to the GC signal. Simple repeats provide
weak evidence against uniquely mappable, transcription-associated sequence.
These are biological heuristics: introns can contain repeats, exons can be
CpG-rich, and neither a splice-like motif nor high GC establishes transcription.

All filters pool over the entire valid convolution range. Directional splice
motifs occur in reverse-complement pairs; all other features are palindromic or
belong to complete phase/strand sets. Thus the score is invariant to reverse
complementation, appropriate for reference-plus-strand windows near genes on
either strand. An N cannot satisfy a required motif base.

The score has a fixed offset of −3.75. This sets an uncalibrated classification
threshold and does not affect AUROC. There is no positional prior or claim that
the score is a calibrated probability.

Validation passed using only the permitted commands:

- `python3 check.py`: accepted all 32 filters, with widths 1–32.
- `python3 run.py validate_model.py`: passed determinism, class mapping,
  dimensions, finite outputs, reverse-complement invariance on 26 synthetic
  inputs, agreement between two convolution implementations, and required
  splice-motif bases.

The validation script contains no optimizer or fitting procedure, and no model
constants were changed in response to synthetic results. Real-data AUROC and
threshold-based metrics remain unknown. DNA sequence alone cannot determine
K562-specific transcription or histone-mark occupancy.
