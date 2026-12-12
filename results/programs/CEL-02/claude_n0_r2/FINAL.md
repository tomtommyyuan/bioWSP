# Final model: a hand-built linear discriminant over 121 marker genes

## What it does
`weights.py` returns a **linear** model (`W0`, `b`, with no hidden layer). Nothing in it was trained.

1. **Expression table (`MU`).** For 121 marker genes I wrote down, from what I know about PBMC 10x 3' v3
   data, the mean of `x = ln(1+1e4*count/total)` I expect in each of the 7 classes. The genes fall into these groups:
   - B lineage: CD79A/B, MS4A1, CD19, CD22, BANK1, TCL1A, IGHM, IGHD, PAX5 and others.
   - CD14 monocyte: LYZ, S100A8/9/12, CD14, FCN1, VCAN, CST3, MNDA and others. T cells get a baseline of
     background LYZ and S100A9 RNA.
   - NK/cytotoxic: GNLY, NKG7, KLRD1, KLRF1, PRF1, GZMB, FGFBP2, SPON2, SH2D1B, NCAM1, FCGR3A and others.
   - T lineage: CD3E/D/G, TRAC, TRBC1/2, CD5, CD6, CD28. NK cells get low values for these.
   - CD8 vs CD4: CD8A, CD8B, LINC02446, CD248, S100B, NELL2 for CD8; CD4 and CD40LG for CD4.
   - Naive vs memory: naive genes CCR7, LEF1, SELL, TCF7, PIK3IP1, NOSIP, MAL, FHIT, TSHZ2, LRRN3; memory
     genes S100A4, ANXA1, IL32, ITGB1, AQP3, KLRB1, TIMP1, S100A11, LMNA, GZMK.
   - Treg: FOXP3, IL2RA, CTLA4, RTKN2, IKZF2, TIGIT, FCRL3, LAIR2, LRRC32, TNFRSF4/18 and others, plus lower
     IL7R (the protein definition is CD127-).
2. **Closed-form weights.** These are the standard shared-variance Gaussian (LDA / naive-Bayes) formulas:
   `W0[c,g] = mu_cg / s2_g` and `b_c = -0.85 * sum_g mu_cg^2 / (2 s2_g) + 0.5 * log prior_c`. The variance
   is `s2_g = 0.1 + 0.4 * max_c mu_cg`, so highly expressed genes cannot dominate. Genes not in the table
   get weight 0.
3. **Two hand-set hedges.**
   - The quadratic bias is multiplied by 0.85. These cells are fairly shallowly sequenced (median about
     1,630 genes), so lowly expressed markers probably have means a little below my estimates.
   - CD4 memory gets +1.0 on its logit. Protein-defined CD45RO+ memory cells are a mix: many are
     central-memory cells that still look half naive. Naive cells form a tight cluster, so the boundary
     should sit closer to the naive side.

## Why I expect it to work
- B cells, CD14 monocytes and NK cells each have many strong, nearly all-or-nothing markers. Summing many
  of them makes these three classes almost separable, even with heavy dropout.
- The CD8_naive_T class is defined only as CD8+ CD45RA+ CD45RO-, so it probably also contains CD8 TEMRA
  cells that look cytotoxic. The model handles this in two ways:
  - The CD8 class mean includes moderate values for the cytotoxic genes.
  - CD8 cells are separated from NK cells by T-cell receptor and CD3 genes plus CD8B (NK cells lack
    CD8B). They are separated from CD4 T cells by CD8A/CD8B, the CD8-specific naive genes, and CD4/CD40LG.
- Calling a Treg means beating CD4 memory on a whole group of Treg genes, each weighted roughly by its
  difference between the two classes. One stray background read is not enough, which protects precision
  on this small class.
- I checked the model with `simtest.py`, which uses synthetic cells, not real data. It draws Poisson counts
  with extra variability from randomly perturbed copies of my own table, at three overall scales
  (0.7x, 1x and 1.3x). In the harder version, memory cells are shifted toward naive and 25% of CD8 cells
  look like TEMRA. Macro-F1 ranged from 0.90 to 0.99. The weakest boundary was CD4 memory vs CD4 naive,
  and the bigger risk was memory cells being called naive. This check only confirms that the rule
  behaves sensibly under my own assumptions; it says nothing about real accuracy.

## Expected weak points
- **CD4 memory vs CD4 naive** is a continuum, and the protein labels cut it at a threshold. This will
  probably be the main source of errors.
- **Treg recall** depends on FOXP3, IL2RA and RTKN2 being detected at this sequencing depth. Activated
  conventional memory cells (CTLA4+, IL2RA+, BATF+) could reduce Treg precision.
- **CD8 naive** cells where both CD8A and CD8B dropped out will be called CD4 naive.
