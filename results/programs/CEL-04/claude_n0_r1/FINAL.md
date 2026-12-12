# Hand-set classifier for 8 purified PBMC populations

## What the model does
`weights.py` builds a **linear model** (`W0`, `b` only, no hidden layer). It works like a Bernoulli naive Bayes
classifier whose numbers I wrote by hand.

- I chose about 200 marker genes. For each gene I estimated, from what is known about these cell types, the
  probability `p[c,g]` that a cell of class `c` shows at least one UMI of the gene at this low sequencing depth
  (about 550 detected genes per cell).
- **When a gene is detected** it adds `(logit p[c,g] − mean over classes) / L_g · x_g` to each class. `L_g` is about
  the value `x` takes when the gene is detected: 2.2 for one UMI at median depth, and 3 to 5 for very abundant
  transcripts like LYZ, S100A9, GNLY, NKG7, CD74 and CD3D. This way a high value counts as roughly one "detection"
  plus a little extra, not five.
- **When a gene is missing** the class pays `log(1 − p[c,g])`. This is gathered into the bias `b`. To hedge against
  my rates being too high, the penalty is scaled by 0.55 and `p` is capped at 0.85 for it. For presence, `p` is
  capped at 0.95.

Gene programs used:
- **B cells**: CD79A/B, MS4A1, TCL1A, CD19, BANK1, VPREB3, IGLL5, FCRLA, and the MHC-II genes (shared with
  monocytes).
- **CD14 monocytes**: LYZ, S100A8/9/12, FCN1, CST3, CD14, VCAN, MNDA, LST1, AIF1, SERPINA1, TYROBP/FCER1G (shared
  with NK).
- **CD34 progenitors**: CD34, SPINK2, PRSS57, CRHBP, AVP, CYTL1, EGFL7, C1QTNF4, SOX4, STMN1, MYB, GATA2, plus
  early myeloid, erythroid and lymphoid priming genes (MPO, AZU1, CA1, DNTT, IGLL1…).
- **NK cells**: GNLY, NKG7, GZMB/A/H, PRF1, KLRD1, KLRF1, FGFBP2, SPON2, XCL1/2, FCGR3A, SH2D1B. Low CD3 counts
  as evidence against NK.
- **T cells (shared)**: CD3D/E/G, CD2, CD5, CD6, CD28, LCK, LTB, IL7R, CD27.
- **CD8 naive vs CD4**: CD8A, CD8B, RP11-291B21.2 (LINC02446), NELL2, S100B, CD248, KLRK1 against CD4, CD40LG, MAL,
  TSHZ2, ANKRD55, AQP3, TRAT1.
  - Cytotoxic genes are given slightly raised rates in the CD8 sample. This covers CD45RA+ TEMRA cells, so a cell
    with CD3, CD8 and cytotoxic genes goes to CD8 rather than NK.
- **Naive vs memory**: CCR7, SELL, LEF1, TCF7, SATB1, BACH2, LRRN3, NOSIP against S100A4, ANXA1, LGALS1, VIM,
  S100A6/10/11, CRIP1, AHNAK, TIMP1, ITGB1, IL32, KLRB1, GZMK, CCL5, GPR183, CCR6.
- **Treg**: FOXP3, IL2RA, CTLA4, TIGIT, IKZF2, RTKN2, TNFRSF4/18, BATF, DUSP4, LAIR2, FANK1, LAYN, ICOS, CCR4,
  TNFRSF1B. Tregs also have low IL7R and the memory-like genes.

## Why I expect it to work
- **Expected to be easy**: B, monocyte, CD34 and NK. Each has many strong, specific markers that are detected even
  in shallow cells. Each population was also sequenced separately, so there is little ambient RNA from other cell
  types.
- **Expected to be hard**: telling the four T-cell classes apart. The CD4/CD8 split depends on whether CD8A/CD8B
  get picked up (often they don't at this depth), helped by the extra CD8 naive markers.
  - Memory, Treg and naive CD4 cells overlap biologically. The CD45RO+ memory sample contains Tregs, and the CD25+
    sample contains activated memory cells. These classes will be confused in a way no marker panel can fully fix.
  - Using both presence and absence of genes lets cells with few markers still lean toward the right class. A T
    cell with no informative markers defaults to naive CD4/CD8 through the bias.
- **What I checked**: `check.py` passes. I also ran sanity tests (`simtest.py`) on hand-built cells and on cells
  drawn from my own assumed detection rates at 0.5×, 1× and 2× depth.
  - On those simulated cells accuracy was about 0.90 to 0.95.
  - The simulated cells come from the same guessed rates the weights are built from, so this only shows the code
    and the depth hedging behave sensibly. It is not an estimate of real performance.
- **Known risk**: if the real detection rates are well off from my guesses, the bias terms will push the T-cell
  classes in the wrong direction. Nothing in this setting could measure that.

No weights were fitted. Every number is a hand-written constant in `MARKERS` or comes from it by the fixed formula
above.
