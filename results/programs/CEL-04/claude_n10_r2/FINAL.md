# Final model

`weights.py` builds a **linear** model (`W0`, `b`; no hidden layer). Every weight is a hand-set constant
attached to a named marker gene. Nothing was fitted to data.

## Structure
Each class logit is a weighted sum of the log-normalised expression of marker genes:

- **B cells**: CD79A/B, MS4A1, CD19, CD22, BANK1, VPREB3, TCL1A, LINC00926, PAX5, FCRLA, BLK, HLA class II...
  Progenitor genes (CD34, SPINK2, DNTT, IGLL1, VPREB1...) count against B, so pre-B / HSPC cells are not called B.
- **CD14 monocytes**: CD14, FCN1, VCAN, S100A8/9/12, LYZ, CST3, MNDA, CSTA, SERPINA1, MS4A6A, CD163, FPR1...
  Progenitor and granule genes (CD34, MPO, ELANE, AZU1, PRTN3, SOX4, MYB...) count against it.
- **CD34 progenitors**: CD34, PRSS57, SPINK2, CYTL1, EGFL7, GATA2, AVP, CRHBP, KIAA0125, PROM1, KIT, MEIS1, BAALC,
  HLF, plus early lymphoid (DNTT, IGLL1, VPREB1) and myeloid/mast (MPO, ELANE, AZU1, CPA3...) progenitor genes.
  These are scaled ×1.3 and given a +1 bias.
- **NK cells**: GNLY, NKG7, KLRF1, KLRD1, PRF1, GZMB, FCGR3A, NCAM1, SH2D1B, SPON2, FGFBP2, TYROBP, FCER1G, KIRs...
  T-cell-only genes (CD3D/E/G, CD5, CD6, CD28, TRAT1, BCL11B, CD8B, CD4) count against NK.
- **All four T classes** share one T-lineage block (CD3D/E/G, CD5, CD6, CD28, TRAT1, BCL11B, LCK, TCF7...).
  On top of it come three contrast axes:
  - CD8 vs CD4: CD8B, CD8A, CRTAM, KLRK1, RUNX3 against CD4, CD40LG, ANKRD55, ZBTB7B. CD8 naive also gets S100B,
    RP11-291B21.2 (LINC02446), NELL2, and the CD45RA+ effector genes GZMH and NKG7.
  - Naive vs memory: CCR7, SELL, LEF1, PIK3IP1, NOSIP, TSHZ2, FHIT, BACH2, LRRN3... against S100A4, ANXA1, IL32,
    KLRB1, LGALS1, ITGB1, TIMP1, GZMK, CCL5... Memory and Treg get the negative side of this axis.
  - Treg vs conventional memory: FOXP3, IL2RA, CTLA4, TIGIT, IKZF2, RTKN2, FCRL3, LAIR2, TNFRSF18, LAYN, F5,
    LRRC32... against IL7R, KLRB1, CD40LG, CCL5 and GZMK (CD25⁻ conventional memory genes).
- Biases: CD34 +1, CD4 naive +1.9, CD8 naive +0.4, Treg +0.2. When few subtype markers are detected, the model
  defaults towards naive CD4, the most common sparse T-cell profile.

## Why I expect it to work
The lineage markers are very specific and highly expressed, so B, monocyte, NK and progenitor cells separate
cleanly even at about 550 detected genes per cell. The T subsets differ by fewer, lower-expressed genes (CD4,
CD8A/B, FOXP3 and IL2RA are often not detected). Summing many partially informative genes along each biological
axis makes the call robust to any one gene dropping out.

## Dev results (7 of 10 evaluations used)
| eval | change | macro-F1 |
|---|---|---|
| 1 | first marker model | 0.805 |
| 2 | + progenitor penalties, + ribosomal-protein term, CD4 naive bias | 0.766 (ribosomal term acted as a large offset; removed) |
| 3 | ribosomal term removed | 0.835 |
| 4 | stronger Treg/memory markers | 0.837 |
| 5 | monocyte reweighting, Treg bias 0.6 | 0.836 |
| 6 | Treg axis pruned to specific genes, Treg bias 0.2 | 0.838 |
| 7 | naive biases raised (final) | **0.839** (accuracy 0.840) |

Final per-class dev F1:

| class | F1 |
|---|---|
| B | 0.979 |
| CD14 monocyte | 0.931 |
| CD34 progenitor | 0.907 |
| NK | 0.995 |
| CD4 memory | 0.632 |
| CD8 naive | 0.926 |
| CD4 naive | 0.803 |
| Treg | 0.541 |

## Remaining errors
- About 12% of the CD34 sample (50/400) is called monocyte however the monocyte weights are set. These are most
  likely monocyte-like cells within the CD34+ purified sample, not progenitors.
- Treg vs CD4 memory accounts for most of the remaining error (about 110 + 145 cells). The populations overlap
  biologically: CD45RO+ memory cells include Tregs, and the CD25+ sort includes activated conventional memory cells.
  Moving the bias only swapped errors between the two classes.
