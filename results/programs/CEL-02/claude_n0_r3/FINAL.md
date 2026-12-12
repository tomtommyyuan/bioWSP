# Final model: hand-set marker-gene linear classifier

`weights.py` builds a **linear** model (`W0`, `b` only, no hidden layer). Every weight is a
hand-picked constant for a known marker gene (about 550 non-zero entries). Nothing was fitted
or trained.

## Structure
Each class logit is a sum of marker "modules". A module is a weighted sum of log-normalised
expression. Each class combines modules with a coefficient:

| Class | Positive modules | Negative modules |
|---|---|---|
| B_cell | B lineage (MS4A1, CD79A/B, CD19, BANK1, PAX5, IGHM/IGHD, TCL1A, ...) | T, monocyte and NK guard genes |
| CD14_monocyte | monocyte lineage (CD14, LYZ, S100A8/9, FCN1, VCAN, CSF3R, MNDA, S100A12, ...) | T, B and NK guard genes; FCGR3A slightly |
| NK_cell | NK lineage (GNLY, NKG7, KLRF1, KLRD1, PRF1, SPON2, SH2D1B, NCAM1, KIRs, FCGR3A, ...) | strong pan-T guard (CD3E/D/G, TRAC, BCL11B, CD5/6, CD28) |
| all T classes | pan-T lineage (CD3E/D/G, TRAC, TRBC1/2, CD5, CD6, CD28, BCL11B, LCK, ...) | NK, monocyte and B guard genes |
| CD4 classes | CD4 module (CD4, CD40LG, ANKRD55) | CD8 module (CD8A, CD8B, CD8B2, LINC02446, S100B, NELL2, CRTAM) |
| CD8_naive_T | CD8 module | CD4 module ×0.5 |
| CD4_memory_T vs CD4_naive_T | ±0.5 × (memory − naive). Memory genes: S100A4, ANXA1, LGALS1, KLRB1, IL32, ITGB1, AHNAK, CRIP1, S100A11, TIMP1, AQP3, GZMK, ... Naive genes: CCR7, SELL, LEF1, TCF7, NOSIP, LRRN3, FHIT, TSHZ2, BACH2, PECAM1, SOX4, TRABD2A, ... | |
| Treg | CD4 terms, +0.25 × (memory − naive), and a Treg module (FOXP3 ×2.5, RTKN2, IL2RA, CTLA4, IKZF2, TIGIT, FCRL3, LAIR2, F5, TNFRSF18, LAYN, ...) | IL7R, because Tregs are CD127-low |

I set the biases by hand so that the boundaries fall roughly midway between my own estimates
of typical expression for each class.

For CD8_naive_T, the NK-guard and memory penalties are deliberately weak. The protein gate
(CD8+ CD45RA+ CD45RO−) also captures CD8 TEMRA cells, which carry cytotoxic/NK-like and
memory-like transcripts. Those cells should still be called CD8_naive_T, which works because
the CD8 and pan-T modules outweigh those penalties. Real NK cells are kept out by their lack of
CD3/TRAC/BCL11B transcripts.

## Why I expect it to work
- **B, monocytes, NK and T cells** separate cleanly on RNA. Each logit uses many redundant,
  strongly expressed markers, so dropout in any one gene doesn't matter much. The guard terms
  pull down a logit when another lineage's markers are present.
- **CD4 vs CD8:** CD8A/CD8B are well detected in CD8 T cells. The CD4 module and the negative
  CD8 term keep CD4 cells out of the CD8 class.
- **Treg:** FOXP3 and RTKN2 are nearly exclusive to Tregs. I added IL2RA, CTLA4, IKZF2, TIGIT
  and FCRL3 for cells where FOXP3 drops out. The Treg bias is set fairly conservatively, because
  Tregs are a small class and false positives from the large CD4-memory class would hurt Treg
  precision, and therefore macro-F1.
- **Naive vs memory CD4** is the weakest point. The labels come from the CD45RA/RO protein
  isoforms, which 3' RNA can't see, and central-memory cells still express CCR7/SELL. The model
  therefore uses many markers on each side (S100A4/ANXA1/ITGB1/AQP3/KLRB1 against
  LRRN3/TSHZ2/FHIT/LEF1/PECAM1). I expect most of the errors to be here.

## Checks performed
- `python3 check.py` passes: W0 has shape (7, 33538) and b has shape (7,).
- `sim.py`, run through `python3 run.py sim.py`, passes cells I built by hand from guessed
  per-class mean expression, plus dropout noise, through the model. All prototypes, including a
  CD8 TEMRA prototype, get the intended class.
- This check is circular: the prototypes come from the same beliefs as the weights. It only shows
  the model is wired correctly and the biases aren't badly off. It does not estimate the real
  score, which can only come from the hidden test set.
