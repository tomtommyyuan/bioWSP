# Hand-written enhancer detector

`weights.py` implements `build(features, classes)` using only NumPy and fixed,
hand-chosen constants. It returns 63 convolutional filters, with widths from
1 to 32, and a linear two-class output. It performs no training, parameter
fitting, file access, network access, or process creation.

## What the model does

- **Five composition filters** measure whole-window and central GC and CpG
  frequencies, plus whole-window TpA frequency. GC contributes the strongest
  broad signal; CpG contributes a smaller positive signal and TpA a small
  negative signal. Most composition weight covers the entire window, with a
  modest central emphasis.
- **Forty-seven motif filters** recognize consensus approximations for 28 TF
  families, including AP1, ETS/SPI1, SP1/KLF, GATA, RUNX, TEAD, CEBP, FOX,
  SOX/POU, NFKB, STAT/IRF, nuclear receptors, and several others. Max pooling
  records the strongest match for each filter. Degenerate consensus positions
  accept their IUPAC alternatives; selected flanks have weaker weights and
  selected longer motifs tolerate substitutions. These are manual motif
  approximations, not measured position-weight matrices.
- **One additional AP1 filter** uses mean pooling to give a small contribution
  for each exact AP1 occurrence, supplementing its strongest-site feature.
- **Ten repeat filters** penalize the fraction of 16-base stretches restricted
  to any two-base alphabet and matches to two Alu consensus anchors in either
  orientation. These help counter GC-rich or repetitive sequence that could
  otherwise accumulate positive evidence.

Every directional motif has a reverse-complement partner with the same output
weight. Palindromes are included once. The complete score is invariant to
reverse-complementing the input. Unknown bases contribute zero input evidence.
Class names determine the output-row ordering.

## Why it may work

Human regulatory elements often combine GC/CpG enrichment with recognizable
binding sites for transcription factors. The composition features provide a
broad prior; the motif features add evidence for multiple regulatory programs
without assuming a particular tissue. Contributions from distinct families
can accumulate in windows containing several sites. Repeat penalties address
some likely sequence-based false positives.

These are biological heuristics. Enhancer status also depends on chromatin,
cell type, and genomic context unavailable to this model. The architecture
cannot explicitly model cooperative motif spacing or distinguish all other
GC-rich functional elements. Some genuine repeat-derived enhancers may also
be penalized.

The enhancer-logit intercept is fixed at -4.30 as a rough decision prior. It
does not affect AUROC. Accuracy, sensitivity, specificity, and the predicted
positive fraction depend on this uncalibrated threshold.

## Validation

- `python3 check.py` passes: 63 filters, widths 1–32, valid shapes and values.
- `python3 run.py verify_model.py` passes checks for determinism, finite
  outputs, reverse-complement invariance, class ordering, and AP1 activation.

All checks used synthetic inputs only. The supplied checker's random batch
received 100/100 enhancer predictions; that is not a genomic accuracy estimate
and was not used to tune the model. No real data or hidden-test feedback was
available, and no biological AUROC or accuracy is claimed.
