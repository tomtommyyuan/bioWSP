# Hand-written PBMC CITE-seq classifier — summary

## What the model does
`weights.py` builds a **prototype classifier** (a nearest-centroid / diagonal-LDA style model) with no training.

1. **Expected-expression table (my knowledge).** For about 125 marker genes I wrote down the expected mean
   log-normalised expression, `ln(1+10000·count/total)`, in 10 cell populations ("prototypes") typical of 10x 3' v3 PBMC data:
   B, CD14 monocyte, CD56dim NK, CD56bright NK, CD4 central memory (TCM), CD4 effector memory (TEM), CD8 naive,
   CD8 TEMRA, CD4 naive, Treg. I set non-zero background levels where ambient RNA is expected (LYZ, S100A8/9, IGKC, …).
   Each gene also has a reliability factor (0.5–1) that down-weights genes I'm less sure of or that overlap heavily with others.
2. **Linear score per prototype.** `s_p(x) = Σ_g rel_g·(μ_pg·x_g − μ_pg²/2)/σ²_g + log prior`. This is the Gaussian
   log-likelihood with a shared variance per gene, dropping terms that are the same for every prototype.
   `σ²_g` comes from a simple negative-binomial count model (about 3,500 UMI per cell, dispersion 2.5). It is the
   **largest** within-prototype variance of the log-normalised value, plus a floor. This keeps sparse markers such as
   FOXP3 or RTKN2 from being over-trusted: a single stray count gives limited evidence, unlike plain pooled-variance LDA.
3. **Classes as a max over prototypes.** NK, CD4_memory_T and CD8_naive_T each have two prototypes. The class logit
   is `max(s_a, s_b) = s_a + relu(s_b − s_a)`, computed exactly by 3 hidden ReLU units (H = 3). The other classes are
   purely linear.
4. **Priors.** The bias includes the log of the class frequencies given in TASK.md, plus a mixture weight for each
   prototype inside its class.

## Why I expect it to work
- **Lineages** (B / monocyte / NK / T) are separated by many strong, well-known markers. Examples: MS4A1, CD79A/B,
  IGHM, TCL1A for B; LYZ, S100A8/9, FCN1, VCAN, CD14 for monocytes; GNLY, NKG7, KLRF1, FCER1G and TYROBP with no
  CD3 for NK; CD3D/E/G, TRAC, TRBC for T. These should be close to error-free.
- **The protein-defined classes have a catch.** `CD8_naive_T` is defined only as CD8+ CD45RA+ CD45RO−, so it also
  includes CD8 **TEMRA** cells, which are cytotoxic. That is why the class has a second, cytotoxic prototype
  (GZMH, FGFBP2, CCL5, NKG7 together with CD3/CD8A/CD8B). These cells are kept apart from NK cells by CD3/TCR/CD8B
  and by NK-only genes (KLRF1, SPON2, FCER1G, TYROBP). CD56bright NK cells get their own prototype
  (GZMK, XCL1/2, KLRC1, SELL).
- **CD8 vs CD4** uses CD8A/CD8B against CD4/CD40LG, with NELL2, CD248 and LINC02446 as weaker support.
- **Naive vs memory CD4** uses naive genes (CCR7, LEF1, SELL, LRRN3, MAL, TCF7, FHIT, SATB1) against
  memory/effector genes (S100A4, ANXA1, IL32, KLRB1, AQP3, ITGB1, S100A11, LGALS1, TIMP1, LMNA, AHNAK, CCL5, GZMK).
  The two memory prototypes (TCM and TEM) deal with memory being a continuum.
- **Treg** uses FOXP3, IL2RA, CTLA4, RTKN2, IKZF2, TIGIT, TNFRSF4/18, DUSP4, LAYN, F5, CCR4 and low IL7R,
  on top of the CD4 T-cell profile.

## Checks done
- `python3 check.py` passes: W0 (7, 33538), b (7,), W1 (3, 33538), b1 (3,), W2 (7, 3). All marker gene names were
  found in `features.txt`.
- `sim_test.py` (run with `run.py`) draws synthetic cells from my own negative-binomial version of the table. I also
  ran it with random log-normal errors added to the table (sd 0.5–1.0) and with heavier dispersion plus background.
  Macro-F1 was 0.93–0.97, and the errors were almost all CD4 naive ↔ CD4 memory and CD8 → CD4 naive.
  **This test is circular**, because the cells come from the same assumptions as the weights. It confirms the code is
  correct and the decision rule is reasonably robust, not the real accuracy.

## Expected weaknesses
On real data I expect B, monocytes and NK to be very accurate. The main errors should be **CD4 naive vs CD4 memory**:
many central-memory cells look naive at the RNA level, and the label comes from CD45RA/RO protein. **Treg** recall
will be limited by how often FOXP3/IL2RA/CTLA4 are detected. If my expected-expression values are off, it will mostly
show as a shift in the naive/memory boundary.
