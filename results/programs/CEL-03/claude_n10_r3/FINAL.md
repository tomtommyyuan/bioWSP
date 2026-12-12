# Hand-written marker-gene classifier for 7 protein-defined PBMC types

## What the model does
`weights.py` builds every weight from hand-picked lists of marker genes. Nothing is trained or fitted.

1. **Module scores.** Each module is a weighted mean of the log-normalised expression of its genes, so it is
   linear in `x`. The modules are:
   - B (MS4A1, CD79A/B, BANK1, CD19, CD22, PAX5, IGHM/IGHD, ...)
   - MONO (CD14, LYZ, S100A8/9/12, VCAN, FCN1, CST3, CSF1R, MNDA, ...)
   - NK (KLRF1, SH2D1B, NCAM1, FCER1G, TYROBP, KLRC1, XCL1/2, TRDC; the cytotoxic genes it shares with T cells get low weight)
   - T (CD3E/D/G, TRAC, TRBC1/2, CD5, CD6, CD28, BCL11B)
   - CD8 (CD8B weighted above CD8A, because NK cells express CD8A but not CD8B; also NELL2, LINC02446, ...)
   - CD4 (CD4, CD40LG, ...)
   - NAIVE (CCR7, LEF1, TCF7, SELL, LRRN3, NOSIP, ...)
   - MEM (S100A4, ANXA1, KLRB1, ITGB1, LGALS1, AHNAK, TIMP1, FAS, ICOS, ...)
   - TREG (FOXP3, IL2RA, RTKN2, CTLA4, IKZF2, FCRL3, LAIR2, TIGIT, ...)
   - IL7R (CD127; negative for Treg)
   - CTL (CCL5, GZMA/K/H, CST7, NKG7)
   - TEMRA (GZMH, GNLY, FGFBP2, GZMB, PRF1, CX3CR1, ADGRG1)
2. **Linear part (W0, b).** Each class logit is a hand-set combination of module scores.
   - Lineage modules separate B, monocytes, NK and T cells.
   - Within T cells, CD8 vs CD4, naive vs memory, and the Treg module separate the four T classes.
   - Biases set the boundaries between the T classes.
3. **One hidden ReLU unit (H=1).** It detects "TEMRA-like T cells": relu(TEMRA + 1.5·T − 4·NK-specific − 2.5).
   When it fires it raises CD8_naive_T and lowers the CD4 classes.

## Why I expect it to work
- These are standard, robust 10x markers for each lineage. B, monocyte and NK cells are separated almost perfectly.
- The labels come from protein gates, which matters in one place: CD8+CD45RA+CD45RO− (the `CD8_naive_T` gate) also
  catches **CD8 TEMRA** effector cells. In RNA these look like NK cells. So the CD8 class does not penalise cytotoxic
  genes. NK cells are told apart from it by CD3/TCR transcripts, by CD8B (not CD8A), and by NK-only genes. Adding
  this rule took dev macro-F1 from 0.89 to 0.92.
- The test set has about 2.3× the Treg share of dev. So I set the Treg threshold a little permissive: its precision
  should be higher on test than on dev.

## Dev results (dev set, 6,001 cells; 8 of 10 evaluations used)
History of macro-F1: 0.811 → 0.891 → 0.924 → 0.937 → 0.926 → 0.938 → 0.936 → **0.938 (final)**.

Final model: **macro-F1 0.9378, accuracy 0.9787**

| class | recall | precision | F1 |
|---|---|---|---|
| B_cell | 0.995 | 1.000 | 0.997 |
| CD14_monocyte | 1.000 | 0.994 | 0.997 |
| NK_cell | 0.980 | 0.996 | 0.988 |
| CD4_memory_T | 0.939 | 0.965 | 0.952 |
| CD8_naive_T | 0.960 | 0.955 | 0.957 |
| CD4_naive_T | 0.943 | 0.889 | 0.915 |
| Treg | 0.759 | 0.759 | 0.759 |

Remaining errors:
- **CD4 memory vs CD4 naive (36 memory cells called naive, 9 the other way).** Central-memory CD4 cells keep
  CCR7/SELL, so the RNA is ambiguous.
- **Treg (29 dev cells).** CD45RA+ Tregs with low FOXP3 tend to be called CD4 naive.

`probe.py` is a helper that runs the model on hand-written example cell profiles. It does no fitting.
