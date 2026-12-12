# Final model: a hand-written mixture-of-centroids classifier

## What it does
`weights.py` builds a Gaussian (LDA-style) classifier over about 170 marker genes. None of the numbers were fitted.

1. **Expression table (`TABLE`).** For each of the 7 classes I wrote down the approximate mean
   `ln(1+CP10k)` of each marker gene in 10x 3' PBMC data. The values come from what I know about these cell types:
   - T-cell genes (CD3D/E/G, TRAC, TRBC1/2, CD5, CD6, CD28, BCL11B …)
   - CD8 vs CD4 (CD8A, CD8B, NELL2, LINC02446, S100B, CRTAM vs CD4, CD40LG, TSHZ2, ANKRD55, TRABD2A)
   - naive vs memory (CCR7, LEF1, TCF7, SELL, NOSIP, PIK3IP1, FHIT, LRRN3, SATB1 vs IL32, S100A4, ANXA1, AQP3, ITGB1,
     KLRB1, LGALS1, AHNAK, CRIP1, TIMP1 …)
   - Treg (FOXP3, IL2RA, RTKN2, CTLA4, IKZF2, FCRL3, TIGIT, LAIR2, HACD1, F5, TNFRSF18, and lower IL7R)
   - NK (GNLY, NKG7, KLRF1, SH2D1B, FCER1G, TYROBP, KLRD1, NCAM1 …)
   - B (CD79A/B, MS4A1, CD19, BANK1, TCL1A, Ig genes, HLA class II)
   - CD14 monocytes (LYZ, S100A8/9/12, CD14, FCN1, VCAN, CST3 …).
2. **Score.** Each population (component) gets
   `s_c(x) = Σ_g (μ_cg·x_g − μ_cg²/2)/var_g + log prior_c`. The variance rule is `var_g = 0.3 + 0.25·max_c μ_cg`.
   The class priors come from the test-set class sizes in TASK.md, used at half strength because macro-F1 rewards the
   small classes (mainly Treg).
3. **Several components per class, through the hidden layer (H = 5).** For each class, `W0`/`b` hold a "base"
   population. Some classes also contain a second, different-looking population, which gets its own hidden unit
   `relu(s_extra − s_base)` with weight 1 into that class. The class logit is then about `max(s_base, s_extra)`. The
   extra populations are:
   - **CD8 TEMRA/effector cells.** They are CD45RA+ CD45RO−, so the protein rule labels them `CD8_naive_T`, but their
     RNA looks cytotoxic and NK-like. Without this component they would be called NK. With it, the decision between
     them depends on T-cell genes (CD3, TRAC/TRBC, CD8B, CD5/6) against NK-only genes (KLRF1, SH2D1B, FCER1G, NCAM1).
   - CD56-bright NK cells.
   - GZMK/CCL5/KLRB1-high effector-memory CD4 cells.
   - Intermediate monocytes that are still CD14+.
   - Plasmablasts, which may expand after vaccination.

## Why I expect it to work
- **Lineage calls should be very accurate.** B, monocyte, NK and T cells differ in dozens of strongly expressed
  genes, so the margins are large even with dropout and ambient RNA (LYZ and S100A8/9 are deliberately given small
  levels in non-monocytes).
- **Lineage genes cancel inside the T-cell classes.** The four T-cell classes share the same values for genes they
  express equally, so those genes drop out of the comparison. The choice between T subtypes then depends only on
  subtype genes, each backed by several redundant markers to cope with dropout.
- **Expected weak points** are protein boundaries that the RNA only partly shows:
  - CD4 central memory vs CD4 naive (CCR7/SELL are shared, so the call relies on IL32, S100A4, ANXA1, AQP3, ITGB1,
    LEF1 and FHIT).
  - Treg vs activated CD4 memory.
  - CD8 cells where both CD8A and CD8B dropped out.

## Checks run
- `python3 check.py` passed: shapes are valid and H = 5.
- `simtest.py` and `simtest2.py` (run with `run.py`) found that all marker names exist in `features.txt`. Synthetic
  cells, sampled negative-binomially from my own profiles, came out about 98% correct, with the expected small
  confusions (Treg→CD4 memory/naive, CD8→CD4 naive). This only shows the code behaves as designed. It says nothing
  about accuracy on real data. No weights were tuned on these tests.
