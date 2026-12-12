# Hand-written 16-class PBMC classifier: final notes

## What the model does
`weights.py` is a **linear, shared-variance Gaussian (LDA / nearest-centroid) classifier** over a panel of
about 160 marker genes. It has no hidden layer: the `GATES` list is empty, so `W1/b1/W2` are not emitted.

- For each marker gene I wrote the expected mean log-normalised expression (ln(1+CP10k)) in each of
  the 16 classes. These values come from prior knowledge of PBMC 10x data and published
  Azimuth/Hao et al. marker lists; they are in the `TABLE` string, with group shortcuts such as
  `T=`, `CD4=`, `NK=`, `B=`. Genes cover:
  - **Lineage:** CD3D/E/G, TRAC/TRBC, BCL11B, CD5/6/28, MS4A1, CD79A/B, LYZ, CST3, S100A8/9,
    HLA-DR and others.
  - **CD4 vs CD8:** CD8A, CD8B, CD4, CD40LG.
  - **Naive / memory / effector:** CCR7, LEF1, TCF7, SELL, IL7R, IL32, S100A4, ANXA1, AQP3,
    ITGB1, GZMK, CCL5, GZMH/B, NKG7, GNLY, PRF1 and others.
  - **Subset-specific:** FOXP3/IL2RA/CTLA4/RTKN2 (Treg); SLC4A10/TRAV1-2/ZBTB16 (MAIT);
    TRDC/TRGC/TRDV2/TRGV9 (γδ T); XCL1/2/SPINK2/KLRC1 vs FCGR3A/FGFBP2/SPON2 (NK bright vs dim);
    TCL1A/IGHD/FCER2 vs CD27/TNFRSF13B/IGHA/IGHG (naive vs memory B); FCER1A/CD1C/CLEC10A (cDC2);
    LILRA4/CLEC4C/IL3RA/SERPINF1 (pDC); CD14/VCAN vs FCGR3A/MS4A7/CDKN1C (classical vs
    non-classical monocytes).
- The logits are `sum_g (mu[c,g]*x_g - mu[c,g]^2/2) / var_g + bias_c`, which is linear in x.
  - `var_g` is a simple rule (0.35–0.70, larger for dropout-prone mid-level genes).
  - A per-gene importance `w=` divides it for key discriminators: CD8A/B ×3; CD3, TRDC-family,
    MAIT and cDC2 genes ×1.5–2. The very abundant but noisy LYZ, S100A8/9 and CD74 get ×0.5.
- A few hand-set class biases correct systematic shifts: NK-bright −12, cDC2 +2, CD4 naive +1,
  CD4 TEM −1, Treg +2.5, B memory +2.

## Why I expect it to work
Each class is defined by well-established marker genes. Lineage genes (CD3, CD79, LYZ and others)
separate the major lineages with large margins. The fine subsets are then separated by their
canonical markers inside each lineage.

The LDA form compares every class pair through the midpoint of their expected values. This avoids
having to hand-calibrate many separate thresholds. Using many markers per decision gives some
robustness to the heavy dropout of 3' 10x data.

## How it was developed and what dev showed
The only fitting-like steps were bias edits and occasional prototype edits, made by hand after
reading the dev confusion matrix. I used 8 of the 10 dev evaluations.

| eval | change | dev macro-F1 |
|---|---|---|
| 1 | initial prototype table | 0.848 |
| 2 | CD8 / CD40LG / TRDC importance, less cytotoxic CD4 TEM, DC3-like cDC2, biases | 0.867 |
| 3 | CD8 ×3, MAIT genes ×2, bias tweaks | 0.871 |
| 4 | NK-bright shared genes set equal to NK-dim, downweighted S100A8/9/LYZ, upweighted cDC2 markers, CD8-naive genes | 0.876 |
| 5 | stronger NK-bright bias, γδ hidden gate, higher γδ TRBC | 0.882 |
| 6 | removed gate, NK-bright −12, added KLRG1/CCL4/HOPX/PRDM1 | 0.880 |
| 7 | reverted γδ TRBC and the four effector genes, CD4 TEM −1 | **0.8849** (accuracy 0.934) |
| 8 | CD3 ×2, Treg genes ×1.5, bias tweaks | 0.883 (reverted) |

**The final `weights.py` is the eval-7 model** (sha256 `363b92b0cbee`, confirmed by `check.py`).

Per-class dev F1 at eval 7:

| class | F1 | class | F1 |
|---|---|---|---|
| B naive | 0.977 | CD4 naive | 0.891 |
| B memory | 0.959 | CD4 TCM | 0.835 |
| CD14 mono | 0.987 | CD4 TEM | 0.584 |
| CD16 mono | 0.948 | Treg | 0.667 |
| NK dim | 0.978 | CD8 naive | 0.932 |
| NK bright | 0.870 | CD8 TEM | 0.911 |
| cDC2 | 0.922 | MAIT | 0.890 |
| pDC | 1.000 | γδ T | 0.808 |

## Remaining weaknesses
- **CD4 TCM / TEM:** the boundary is a continuum. TCM ↔ TEM accounts for about 100 dev errors.
- **CD8 → CD4:** about 22 CD8 naive cells are called CD4 naive, and about 20 CD8 TEM cells are
  called CD4 TEM. These are likely cells with CD8A/CD8B dropout, which RNA alone can't resolve.
- **γδ T:** about 10 γδ T cells look like CD4 naive, and about 19 NK-dim cells are called γδ T.
- **Treg:** only 22 Treg cells in dev, so its F1 is noisy.
- **Overfitting risk:** the biases were set by looking at dev. I kept those edits few and coarse,
  but the test score may come in a little below dev.
