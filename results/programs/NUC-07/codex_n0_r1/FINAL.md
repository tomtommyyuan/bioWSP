# Hand-written H3K4me3 sequence model

`weights.py` implements `build(features, classes)` using NumPy and 44 fixed
convolutional filters. Every parameter is specified by hand. Building the model
is deterministic and does not read files, access the network, or start processes.
There is no training, fitting, or use of real benchmark sequences or labels.

The main signal is a sequence prior for active promoters:

- Global CpG abundance, with a weaker contribution from the central 600 bases.
- GC abundance and the extent and maximum strength of GC-rich 32-base windows.
- CpGs embedded in locally GC-rich sequence, and pairs of CpGs at ten spacings.
- Smaller contributions from SP/KLF, ETS/GABPA, NRF1, E2F, YY1, NF-Y, CREB/ATF,
  E-box, and TATA consensus matches. These are hand-written consensus detectors,
  not experimentally estimated binding probabilities.
- Small Alu-consensus penalties and penalties for long homopolymer tracts to
  reduce some repeat-driven false positives. An adjacent-GC correction partly
  discounts CpGs attributable simply to high GC content.

H3K4me3 is enriched around active transcription start sites, many of which occur
in CpG islands. CpG-rich promoter sequence should therefore rank above ordinary
CpG-depleted human genomic background. Mean pooling captures extended islands;
max pooling allows focal promoter evidence. Composition features have symmetric
pooling intervals, and non-palindromic motifs receive equal reverse-complement
filters, so the score is invariant to strand orientation.

The negative-class logit is zero; the positive-class logit is the weighted sum
of the pooled features minus 2.8. The offset is a hand-set operating threshold,
not a calibrated probability or a threshold selected from data. It does not
affect AUROC.

Sequence alone cannot establish K562-specific activity, distinguish all active
from inactive CpG-island promoters, or fully identify repeats. CpG-poor active
promoters may be missed. No hidden-set AUROC or accuracy is known.

Validation completed successfully:

- `python3 check.py`: `CHECK OK`, 44 filters, widths 1–32.
- `python3 run.py verify_weights.py`: all architecture, finite-value,
  determinism, reverse-complement symmetry, class-mapping, and qualitative
  synthetic checks passed.

The supplied checker's 100 random inputs all scored positive. Uniform IID DNA
has an expected CpG frequency of 1/16, substantially above typical CpG-depleted
human genomic background, so this is not an estimate of the genomic positive
rate. Constructed CpG-free, all-N, and homopolymer controls scored negative;
the matched-GC CpG-rich control scored higher than the CpG-free control.

Synthetic inputs were not used to choose or fit weights. Their scores do not
estimate performance on real genomic windows; no parameters were changed after
these checks.
