# Final hand-written H3K4me3 detector

The final model is in `weights.py`. It uses 32 convolutional filters, widths
2–32, ReLU activation, and full-window mean pooling. It returns logits in the
required order: `no_H3K4me3`, `H3K4me3`. All weights are fixed, manually specified
constants. Construction uses only NumPy and is deterministic, with no file,
network, or process access.

## Sequence evidence and rationale

H3K4me3 commonly marks active promoters. Human promoter CpG islands retain more
CpGs than the surrounding, often methylated and evolutionarily CpG-depleted
genome. The model detects this sequence signature:

- One exact `CG` filter measures CpG frequency, with output coefficient 30.
- Twenty-nine filters detect two CpGs whose starting positions are separated
  by 2–30 bases. Only the four specified bases have nonzero weights; bias −3
  makes each response an exact-match indicator. Each pooled feature has
  coefficient 6. These features measure short-range CpG clustering.
- Two 32-base filters give a bounded bonus to a CpG in locally GC-rich DNA.
  Each position contributes 1/32 for C or G, and the central C and G positions
  each receive an additional weight of 1. Biases −2.50 and −2.75, paired with
  output coefficients +40 and −40, implement a GC bonus that begins at 50% GC
  and saturates at 75% GC. The bonus requires an exact central CpG.

The negative-class logit is zero. The positive-class logit is the weighted sum
of these features minus 0.6. The intercept is a manual decision threshold,
roughly corresponding to 2% CpGs before the clustering and context bonuses;
it does not affect AUROC. Scores are not calibrated probabilities.

Every feature is invariant under reverse complementation. Full-window pooling
allows the promoter island to lie away from the window midpoint. Standalone
GC abundance, promoter transcription-factor motifs, Alu penalties, and stronger
center emphasis were considered but did not improve the selected design.

## Dev results

Exactly 10 successful evaluations were used, each on the supplied 4,000-window
dev set. No individual real sequences were inspected, and no optimizer,
gradient steps, regression, or parameter fitting was used. Aggregate dev
metrics informed comparison and selection of manually specified designs.
Sensitivity, specificity, and positive share below are the rounded values
printed by the evaluator; classification uses score > 0.

| Call | Hand-written design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | CpG, GC, central emphasis, local GC excess; 5 filters | 0.8532 | 0.7103 | 0.452 | 0.969 | 24.1% |
| 2 | Design 1 plus paired promoter TF motifs; 17 filters | 0.8520 | 0.7340 | 0.508 | 0.960 | 27.4% |
| 3 | Design 1 plus soft Alu-consensus penalties; 13 filters | 0.8139 | 0.6830 | 0.393 | 0.973 | 21.0% |
| 4 | Design 1 plus CpG pairs at spacings 2–30; 34 filters | 0.8560 | 0.7345 | 0.507 | 0.962 | 27.3% |
| 5 | CpG counts and pairs only, removing GC terms; 31 filters | 0.8622 | 0.7498 | 0.543 | 0.956 | 29.4% |
| 6 | Design 5 with a GC-dependent CpG-background correction; 33 filters | 0.8148 | 0.7047 | 0.428 | 0.981 | 22.4% |
| 7 | CpG counts and pairs with stronger central pooling; 60 filters | 0.8511 | 0.7425 | 0.531 | 0.954 | 28.8% |
| 8 | Full-window CpG counts and pairs; 30 filters | 0.8674 | 0.7820 | 0.667 | 0.896 | 38.6% |
| 9 | Full-window CpG count alone; 1 filter | 0.8670 | 0.7718 | 0.626 | 0.917 | 35.5% |
| **10** | **Design 8 plus bounded CpG-gated GC context; 32 filters, final** | **0.8675** | **0.7865** | **0.696** | **0.877** | **40.9%** |

The final evaluated `weights.py` SHA-256 prefix is `e29b5f77a1d4`. Its AUROC is
numerically highest, but the 0.0001 difference from design 8 does not establish
a reliable improvement. These are development results used for model
selection; the hidden test set was not evaluated.

## Validation and limits

`python3 check.py` passed for the final model: 32 filters, widths 2–32, valid
shapes and values, and successful synthetic inference.

`python3 run.py verify_synthetic.py` passed. It checks deterministic construction, finite
scores, reverse-complement invariance, a higher score for a constructed CpG
island than a depleted background, and a higher score for clustered than
dispersed CpGs with identical CpG and GC counts. These are behavioral checks
on constructed inputs, not training or biological performance estimates.

This is a sequence-based promoter proxy. It cannot directly observe K562
chromatin state, may miss active CpG-poor promoters, and may score inactive
CpG-rich promoters highly.
