The final model is in `weights.py`. It contains 49 hand-written convolutional
filters of widths 1–32 and uses only NumPy. `build(features, classes)` is
deterministic and performs no file access, network access, process execution,
training, or fitting.

The score combines these biological priors:

- **CpG-rich promoters:** mean-pooled GC content and exact CpG frequency supply
  the main evidence. H3K4me3 is associated with transcription initiation, and
  many human promoters overlap CpG islands, where CpGs are less depleted than
  elsewhere in the genome.
- **Local sequence context:** thresholded GC content in 32-base windows,
  pairs of CpGs at 15 separations, and CpGs with GC-rich flanks favor clustered
  promoter-like sequence. Mean pooling rewards the extent of this evidence.
- **Promoter motifs:** smaller contributions recognize SP1, KLF-like, ETS/GABP,
  NRF1, YY1, NF-Y, CREB, USF, E2F, TATA, TFIIB, MAZ-like, and EGR-like
  consensuses. SP1 sites are counted by mean pooling; other motifs use max
  pooling. NRF1 and YY1 allow one mismatch at half strength.
- **Repeat correction:** two long Alu signatures receive modest negative
  contributions because GC-rich repeats can imitate promoter composition.
  Their penalties are deliberately small because promoters can flank repeats.

Every feature is reverse-complement symmetric or paired with an equally
weighted reverse-complement filter. Pooling covers all valid positions, with
no assumed promoter position inside the window. The score therefore does not
depend on which strand contains the nearby gene.

All coefficients and the score intercept of -1.7 were specified by hand before
validation. The intercept supplies an uncalibrated classification threshold;
it has no effect on AUROC. The logits are symmetric: the positive-class logit
is half the score and the negative-class logit is minus half the score.

Validation completed successfully:

- `python3 check.py`: CHECK OK; 49 filters, widths 1–32, valid parameters and
  successful execution on the checker's synthetic inputs.
- `python3 run.py validate_model.py`: verified higher scores for CpG-rich
  versus CpG-depleted sequences with identical base composition, the expected
  all-N behavior, reverse-complement invariance on nine constructed inputs,
  and identical parameters across repeated builds.

These checks did not fit or change any weights. No real sequences, labels, or
performance feedback were accessed. Hidden-test AUROC and classification
metrics are unknown. The model represents a general promoter prior: DNA alone
cannot establish K562-specific chromatin activity, and inactive CpG-rich
promoters or active CpG-poor promoters can defeat these heuristics.
