# Final model: hand-set marker-gene linear classifier

`weights.py` builds a **linear** model (`W0`, `b`; no hidden layer). Every weight is a constant written from
prior knowledge of immune-cell gene expression. Nothing was fitted. The only data-driven step was adjusting a few
class biases by hand after looking at dev confusion matrices (7 of the 10 allowed dev evaluations used).

## What it does
`logit_k = b_k + sum_g W0[k,g] * x_g`. Since `x = ln(1+CP10k)` is about 1.5–4 when a gene is detected, each weight
works as "evidence per detection". Genes are added in blocks with weights tiered by specificity:

- **Lineage**:
  - B cells: CD79A/B, MS4A1, CD19, BANK1, TCL1A, VPREB3, …, plus shared MHC-II.
  - CD14 monocytes: LYZ, S100A8/9, FCN1, CD14, VCAN, …; broadly expressed myeloid genes such as CST3, CTSS and PSAP get half weight.
  - CD34 progenitors: CD34, SPINK2, CRHBP, GATA2, KIT, FLT3, AVP, MPO/ELANE, DNTT/VPREB1, …
  - NK cells: GNLY, NKG7, KLRD1/F1, PRF1, GZMB, FCGR3A, NCAM1, KIRs, …
  - T cells (shared by all four T classes): CD3D/E/G, CD5, CD6, CD28, TRAT1, BCL11B, LEF1, TCF7, IL7R, …
- **CD8 vs CD4**: CD8B (3.0) and CD8A (2.5) are the main signal, with weak secondary CD8 genes. CD8 also gets
  cytotoxic genes (GZMH, GNLY, …) because CD45RA+ CD8 sorts include TEMRA-like cells. CD4/CD40LG/ANKRD55/TSHZ2
  go to the CD4 classes.
- **Naive vs memory**: a naive module (CCR7, SELL, LEF1, TCF7, NOSIP, PIK3IP1, FHIT, BACH2, …) for the two naive
  classes. A memory module (S100A4, ANXA1, LGALS1, S100A11, CRIP1, AHNAK, IL32, ITGB1, KLRB1, …) for CD4 memory
  and Treg. There is also a small weight (0.03) on all 75 cytosolic ribosomal-protein genes for the naive classes and
  CD34, which are ribosome-rich. Its expected value (estimated sum ≈255) is subtracted in the bias.
- **CD4 memory vs Treg**:
  - Conventional memory gets Th1/Th17/cytotoxic genes (KLRB1, CCL5, GZMK, CCR6, RORC, …) and CD40LG.
  - Treg gets a tiered program. Tier 1: FOXP3, IL2RA and RTKN2 at 1.6; CTLA4, IKZF2 and LRRC32 at 1.2; LAYN, FCRL3,
    TNFRSF18, IKZF4, CCR8, MAGEH1, … at 0.9. Tier 2: activation genes such as TIGIT, BATF and ICOS at 0.4.
  - IL7R (CD127, low in Treg) counts against Treg.
- **Biases**: the lineage classes start at −3 to −4 (their markers are abundant). Among T classes, CD8 naive gets
  −0.8 relative to CD4 naive, so a T cell with no CD8 reads defaults to CD4.

## Why I expect it to work
Lineage identity is carried by many abundant, highly specific transcripts, so summing them separates the four
non-T classes almost perfectly despite sparse 3' v1 data. Within T cells the signals are weaker. CD8A/B are
missed in about 15% of CD8 cells. The CD4+CD25+ "Treg" sort contains many activated conventional memory cells,
and the CD45RO+ memory sort contains some Tregs, so CD4 memory vs Treg is partly limited by sample purity rather
than by the features.

## Dev results (3,200 cells, 400 per class)
| run | change | macro-F1 |
|---|---|---|
| 1 | first version | 0.764 |
| 2 | removed genes shared by naive and memory (IL7R, FOS, CD69, …) from the memory class; split monocyte genes into specific and broad; CD34 bias | 0.823 |
| 3 | TEMRA genes for CD8, CD40LG, more Treg genes | 0.821 |
| 4 | tiered Treg weights, stronger IL7R penalty | 0.828 |
| **5** | **memory bias −0.5, ribosomal term (final model)** | **0.831** |
| 6 | CD8 and Treg biases +0.4 | 0.814 |
| 7 | CD8 −1.0, Treg −0.6 | 0.830 |

Final model = run 5 (weights sha256 9d5474aa4b34): accuracy 0.831. Per-class F1:

| class | F1 |
|---|---|
| B_cell | 0.983 |
| CD14_monocyte | 0.931 |
| CD34_progenitor | 0.902 |
| NK_cell | 0.994 |
| CD4_memory_T | 0.635 |
| CD8_naive_T | 0.898 |
| CD4_naive_T | 0.765 |
| Treg | 0.542 |

Main remaining errors:
- 159 Treg → CD4 memory and 85 CD4 memory → Treg.
- 54 CD4 naive → memory and 42 CD8 naive → CD4 naive.
- 50 CD34 → monocyte and 13 CD34 → B. These did not move under any change, so they are probably contaminating
  mature cells in the CD34 sort.

Because the bias settings were chosen from 7 dev looks, the test score may be slightly lower than 0.831. Runs 5 and 7
(0.831 vs 0.830) show the result is flat around the chosen setting.

`inspect_genes.py` is a helper I used only to list marker names that are missing from `features.txt`. It is not part of the model.
