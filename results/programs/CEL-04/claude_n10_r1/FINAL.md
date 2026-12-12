# Final model

## What it does
A **linear** model (`logits = W0 @ x + b`, no hidden layer). Every class logit is a hand-weighted sum of the
log-normalized expression of known marker genes: positive weights for genes characteristic of the class, negative
weights for genes characteristic of competing classes. About 390 of the 8 × 32,738 weights are non-zero. Nothing was
fitted. The weights are priors from immunology and from what PBMC scRNA-seq usually looks like, set by hand
(`weights.py`).

How the markers are organised:
- **B cells**: CD79A/B, MS4A1, CD19, TCL1A, VPREB3, BANK1, CD22, FCER2, PAX5, BLK, class-II HLA, …; negative for
  CD3, LYZ and progenitor genes (CD34, SPINK2, PRSS57, DNTT, IGLL1, VPREB1, SOX4).
- **CD14 monocytes**: LYZ, S100A8/9/12, CD14, FCN1, CST3, LGALS2, CSTA, VCAN, MNDA, CD68, SERPINA1, MS4A6A, …;
  negative for T/B genes and for progenitor and granule genes (CD34, SPINK2, PRSS57, MPO, ELANE, AZU1, …).
- **CD34 progenitors**: CD34, PRSS57, SPINK2, GATA2, SOX4, CRHBP, CYTL1, EGFL7, AVP, PROM1, HLF, MEIS1, plus
  lineage-primed progenitor genes (DNTT, IGLL1, VPREB1, MPO, ELANE, CPA3, GATA1) and proliferation genes.
- **NK cells**: GNLY, NKG7, KLRD1, KLRF1, GZMB, PRF1, FCGR3A, NCAM1, SPON2, SH2D1B, AKR1C3, NCR1, KIRs, …;
  strongly negative for CD3D/E/G, CD5, CD28, CD8B and TRAT1, so cytotoxic CD8 T cells are not called NK.
- **T cells** are built from blocks:
  - a shared T block (CD3D/E/G, CD5, CD6, CD28, TRAT1, BCL11B; negative for myeloid, B, NK and progenitor genes);
  - a CD4 block (CD4, CD40LG; CD8A/CD8B strongly negative);
  - a CD8 block (CD8A, CD8B, NELL2, CD248, S100B; CD4 and CD40LG negative);
  - a naive block shared by CD4 naive and CD8 naive (CCR7, SELL, LEF1, TCF7, NOSIP, LDHB, PIK3IP1, …; negative for
    the antigen-experienced and Treg genes);
  - an antigen-experienced block shared by CD4 memory and Treg (S100A4, ANXA1, IL32, LGALS1, S100A11, VIM, ITGB1, …);
  - a memory-only block (KLRB1, GZMK, CCL5, IL7R, CCR6, CXCR6; Treg genes negative);
  - a Treg-only block (FOXP3, IL2RA, RTKN2, CTLA4, TIGIT, IKZF2, LRRC32, FCRL3, TNFRSF4/18, BATF, …; IL7R/CD127
    negative, because Tregs are CD127-low).
- **Biases**: +0.5 for Treg, +0.6 for CD4 naive and −0.3 for CD4 memory; all others 0. The CD4-naive prior reflects
  that CD8A/CD8B go undetected in some CD8 cells, so a T cell with no CD8 transcript leans CD4. The Treg/memory
  priors offset the low detection of FOXP3 and IL2RA. I set these from the asymmetries in the dev confusion matrices,
  which is the only way the dev data shaped the model.

## Why I expect it to work
The large lineages (B, monocyte, NK, progenitor, T) each have many abundant, specific transcripts. A sum over 30–50
markers holds up when individual genes drop out, which is common here (~550 genes detected per cell). Splitting the
T-cell populations relies on fewer, sparser genes (CD8B/CD8A vs CD4/CD40LG; CCR7/SELL/LEF1 vs S100A4/ANXA1; FOXP3,
IL2RA and RTKN2 vs IL7R and KLRB1), so those classes are where the errors are. The CD4+CD25+ sort also contains
activated conventional memory cells, so part of the Treg/memory confusion is probably unavoidable.

## Dev results (macro-F1 / accuracy)
| eval | change | macro-F1 | acc |
|---|---|---|---|
| 1 | first marker model | 0.7725 | 0.7931 |
| 2 | shared antigen-experienced block for memory + Treg, Treg bias, progenitor negatives for mono/B | 0.8207 | 0.8181 |
| 3 | shared naive block + extra CD8 genes (RGS10, OXNAD1, CRTAM): overshot toward CD8 | 0.7617 | 0.7741 |
| 4 | dropped the broad CD8 genes, CD4-naive prior +0.6 | 0.8196 | 0.8175 |
| 5 | extra Treg/memory genes (TNFRSF1B, LAIR2, TBC1D4, CORO1B, CD40LG, AQP3); reverted | 0.8160 | 0.8134 |
| 6 | **final**: eval-4 model with memory bias −0.3 | **0.8205** | **0.8178** |

Final per-class F1 on dev:

| class | F1 |
|---|---|
| B_cell | 0.972 |
| CD14_monocyte | 0.927 |
| CD34_progenitor | 0.885 |
| NK_cell | 0.993 |
| CD4_memory_T | 0.599 |
| CD8_naive_T | 0.889 |
| CD4_naive_T | 0.736 |
| Treg | 0.563 |

The main remaining errors are CD4 memory ↔ Treg ↔ CD4 naive. There are also about 73 CD34-sample cells called
monocyte or B, most likely contaminating mature cells in the low-purity CD34 enrichment. I used 6 of the 10 dev
evaluations. I expect the hidden-test macro-F1 to be close to the dev value, around 0.81–0.82.
