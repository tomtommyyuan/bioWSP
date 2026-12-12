# Hand-written H3K36me3 sequence model

`weights.py` implements `build(features, classes)` with 48 convolutional filters
of widths 1–32. Every weight, threshold and output coefficient is a constant or
a deterministic expansion of constants. Construction uses only NumPy and does
not read files, access the network, start processes, or fit parameters.

The score combines the following biological priors:

- **GC composition (six filters):** global and central GC content, local GC-rich
  segments, and small penalties for extreme local composition. Gene-rich regions
  and expressed exons tend to be relatively GC-rich. The central half receives
  modest extra weight as a heuristic for a peak-containing window.
- **CpG distribution (eight filters):** a mild penalty for CpG frequency, plus
  penalties for pairs of nearby CpGs. H3K36me3 is associated with transcribed gene
  bodies and gene-body DNA methylation; CpG-dense promoters are a different
  chromatin context. These features temper the GC preference.
- **Splicing (eight filters):** hand-scored donor and acceptor consensuses on
  both strands. Max pooling detects a strong site, while mean pooling scaled by
  the number of positions gives a smaller contribution from multiple sites.
- **Exon-associated motifs (eight filters):** four purine-rich, enhancer-like
  hexamers and their reverse complements. Each receives a small, capped
  contribution because these short motifs are common outside exons as well.
- **Three-base periodicity (twelve filters):** weak GC and purine compositional
  contrasts across all three phases and both signs provide a coding-sequence
  clue without assuming a reading frame.
- **Simple repeats (six filters):** small penalties for homopolymers and
  alternating AT tracts prevent composition alone from overvaluing such regions.

The full score is reverse-complement invariant, including for input containing
unknown bases. This matters because the windows use the reference plus strand
regardless of gene orientation. The negative-class logit is zero; the positive
logit is the weighted feature sum minus 3.2. That intercept is an unfitted
operating threshold and has no effect on AUROC.

These are indirect sequence priors. They cannot determine K562-specific
transcription, distinguish every active gene from an inactive one, or directly
measure the histone mark. No real sequences or labels were inspected, and no
predictive performance or calibration is claimed.

Validation uses `python3 check.py` for the required model checks and
`python3 run.py verify_weights.py` for synthetic checks of determinism, finite
outputs, reverse-complement symmetry, class-order handling, and the all-N
baseline. Synthetic checks are not used to choose or fit weights.

Both commands passed. The checker accepted all 48 filters. The additional checks
covered 15 synthetic inputs and found a maximum reverse-complement logit
difference of approximately 4.44e-16, consistent with floating-point rounding.
