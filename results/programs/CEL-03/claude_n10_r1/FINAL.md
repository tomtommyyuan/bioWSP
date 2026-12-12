# Hand-written PBMC cell-type classifier: summary

## What the model does
It is a linear model (`logits = W0 @ x + b`, no hidden layer). Only 732 of the 7 × 33,538 weights are non-zero,
and each one is a hand-chosen marker-gene weight. `build()` puts the weights together from named gene programmes
(dicts in `weights.py`):

1. **Lineage term (all classes).** Each class gets `6 × mean(x over its lineage markers)` minus
   `3 × mean(x over each other lineage's markers)`. There are four lineages:
   - T: CD3E/D/G, TRAC, TRBC1/2, CD5, CD6, CD28, BCL11B, CD27, IL7R, LEF1, TCF7
   - NK: NKG7, GNLY, KLRD1, KLRF1, PRF1, GZMB, FCER1G, TYROBP, SPON2, CST7, CTSW, SH2D1B, IL2RB, NCAM1, FGFBP2
   - B: MS4A1, CD79A/B, CD19, BANK1, CD22, PAX5, TCL1A, IGHM, IGHD, VPREB3, ...
   - CD14 monocyte: CD14, LYZ, S100A8/9/12, VCAN, FCN1, CSF3R, MNDA, CST3, CTSS, LGALS2, ...

   Genes shared by T and NK cells (CD247, CD2, LCK) are left out of the T set on purpose.
2. **NK vs T.** The NK logit is penalised by the core TCR/CD3 transcripts (CD3E/D/G, TRAC, TRBC1/2, CD8B, CD5,
   CD6). The protein definition of NK requires CD3-.
3. **T-cell subtypes.** Signed weighted sums of these programmes are added to the four T-class logits:
   - CD4 genes (CD4, CD40LG, ANKRD55, TRAT1) vs CD8 genes (CD8A, CD8B, LINC02446, S100B, CD248, NELL2), plus a few
     genes that separate naive CD4 from naive CD8 cells (FHIT, MAL, TRABD2A, IL7R, TSHZ2 vs RGS10, OXNAD1,
     CRTAM, DSC1, CHI3L2).
   - Naive programme (CCR7, LEF1, SELL, TCF7, LRRN3, PIK3IP1, MAL, FHIT, BACH2, ...) vs memory programme (S100A4,
     ANXA1, KLRB1, AQP3, ITGB1, LMNA, TIMP1, GZMK, CCL5, MAF, CCR6, ...).
   - Cytotoxic effector programme (GNLY, GZMB, GZMH, PRF1, FGFBP2, ...). This is **positive** for
     `CD8_naive_T`. The protein gate for that class (CD8+ CD45RA+ CD45RO-) also contains CD8 TEMRA effector
     cells, so penalising cytotoxic genes would wrongly push those cells out of it.
   - Treg programme (FOXP3 strongest, then IL2RA, RTKN2, CTLA4, IKZF2, LRRC32, FCRL3, ...), with negative weights
     on IL7R (Tregs are CD127-), CD40LG and KLRB1. The Treg class also has a bias of -1, because Tregs are rare and
     several of their markers also appear in activated memory cells.

## Why I expect it to work
B cells, monocytes, NK cells and T cells differ in large, well-known blocks of genes. Averaging many markers per
lineage makes the score robust to the heavy dropout in 10x data. Within T cells, every decision rests on several
markers rather than one. CD4 transcripts are often not detected, so CD40LG and the CD8 genes carry much of the
CD4/CD8 call.

## Dev results
The final model scored macro-F1 **0.9385**, accuracy 0.9765. This was dev run 5, and the final file was
re-scored in run 10 with the same result.

| class | recall | precision | F1 |
|---|---|---|---|
| B_cell | 0.986 | 1.000 | 0.993 |
| CD14_monocyte | 1.000 | 0.993 | 0.996 |
| NK_cell | 0.980 | 0.993 | 0.986 |
| CD4_memory_T | 0.934 | 0.941 | 0.938 |
| CD8_naive_T | 0.955 | 0.975 | 0.965 |
| CD4_naive_T | 0.952 | 0.879 | 0.914 |
| Treg | 0.724 | 0.840 | 0.778 |

How the 10 dev runs went:
- **Run 1 (0.797):** the first version gave memory genes too much weight.
- **Run 2 (0.908):** I restructured the T-subtype terms, removed the shared T/NK genes and made cytotoxic genes
  positive for CD8_naive.
- **Run 3 (0.931):** I added the CD3/TCR penalty to the NK logit, which fixed 147 CD8 TEMRA cells being called NK.
- **Runs 4–5 (0.932, 0.9385):** I added the CD4-naive vs CD8-naive genes and balanced them for CD4 memory cells.
- **Run 6 (0.913):** I tried a looser Treg threshold. It added 17 false-positive Tregs for 2 more true ones, so I
  reverted it.
- **Run 7 (0.931):** a more specific Treg gene list gave no gain.
- **Runs 8–9 (0.931, 0.924):** a thresholded hidden unit for "strong Treg evidence" gave no gain, and more boost
  only added false positives. I reverted to the linear model.

Remaining errors are mainly central-memory CD4 cells called naive (CCR7+ cells sit close to the naive state), some
CD8 cells called CD4 memory, and Tregs with no detected Treg transcripts called CD4 naive. Treg F1 is noisy on dev
(29 cells), so small changes moved it by only one or two cells.
