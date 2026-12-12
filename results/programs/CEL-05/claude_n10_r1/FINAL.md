# Hand-written PBMC classifier (16 populations): final model

## What the model does
`weights.py` builds a **linear** model (`W0`, `b`, with no hidden layer). Every number comes from a hand-written table.

1. **Hand-set class centroids.** `TABLE` in `weights.py` lists about 180 marker genes. For each one I wrote down
   my estimate of its mean expression in each of the 16 classes, in the task's units (ln(1+CP10k), averaged over all
   cells of the class including zeros). The estimates come from known biology: the Hao et al. 2021 / Azimuth
   level-2 marker lists and standard immunology. The genes cover:
   - lineage markers: T (CD3E/D/G, TRAC, TRBC, CD5/6, BCL11B), NK (KLRF1, SH2D1B, NCR1, NCAM1), B (MS4A1, CD79A/B,
     PAX5, BANK1), myeloid (LYZ, S100A8/9, CST3, FCN1), pDC (LILRA4, CLEC4C, SERPINF1, PLD4, TCF4) and cDC2 (FCER1A,
     CD1C, CLEC10A);
   - the CD4/CD8 axis (CD4, CD40LG, CD8A, CD8B);
   - the naive/memory axis (CCR7, LEF1, SELL, LRRN3, S100A4, IL32, ANXA1, ITGB1, AQP3);
   - cytotoxic genes (CCL5, GZMK/A/B/H, NKG7, GNLY, PRF1, FGFBP2);
   - subset genes: Treg (FOXP3, IL2RA, CTLA4, RTKN2, IKZF2), MAIT (SLC4A10, TRAV1-2, KLRB1, NCR3), γδ T (TRDC,
     TRGC1/2, TRDV2, TRGV9), CD56-bright NK (XCL1/2, SPINK2, GZMK, KLRC1, CD16 low), B naive vs memory (IGHD, TCL1A,
     FCER2, IL4R vs TNFRSF13B, AIM2, IGHA/IGHG, SSPN, COCH), and CD14 vs CD16 monocytes (VCAN, CD14, S100A12, CSF3R
     vs FCGR3A, CDKN1C, MS4A7, HES4, TCF7L2).
2. **Closed-form conversion to weights.** The centroids are turned into a diagonal, shared-variance Gaussian
   (nearest-centroid / LDA) classifier with a fixed variance rule, `v_g = 0.15 + 0.35 * max_c mu_cg`:
   `W0[c,g] = mu_cg / v_g` and `b[c] = -sum_g mu_cg^2 / (2 v_g) + bias_c`. No optimisation or fitting is involved.
3. **Hand-set biases.** A few prior-like offsets reflect how rare or common a class is (for example -7 for
   NK_CD56bright, +1.2 for Treg, +2 for cDC2, -1 for CD4_TEM).

**Why I expect it to work.** A gene shared by several classes, such as LTB or IL7R across the T-cell subsets, gets
similar weights in each and cancels out. Only genes whose expected level *differs* between two classes separate them.
Missing an expected marker costs evidence (the `-mu^2/2v` term), and finding an unexpected one adds evidence. My first
version used ad hoc marker sums without this cancellation and scored only 0.59 macro-F1. The centroid form scored 0.86
straight away.

## Development history (dev set, 6,000 cells; 8 of the 10 allowed evaluations used)
| eval | change | macro-F1 | accuracy |
|---|---|---|---|
| 1 | ad hoc marker-sum linear model | 0.593 | 0.708 |
| 2 | hand-set centroid / diagonal-Gaussian model | 0.860 | 0.916 |
| 3 | more realistic CD4 TCM/TEM centroids, ICOS, small biases | 0.870 | 0.928 |
| 4 | realistic Treg marker means, GZMK-leaning CD8 TEM centroid, larger biases | 0.860 | 0.928 |
| 5 | NK-bright bias -7, Treg +1.2, γδ T +1.5 | 0.874 | 0.931 |
| 6 | γδ T bias lowered, CD4_TEM -1.5, NCR1 added | 0.874 | 0.933 |
| 7 | lower γδ TCR means (made things worse, reverted) | 0.871 | 0.929 |
| 8 | **final**: γδ means restored, CD4_TEM -1.0, CD8_naive +0.7 | **0.876** | **0.935** |

Final dev F1 by class: B_naive 0.980, B_memory 0.964, CD14_mono 0.985, CD16_mono 0.947, NK_CD56dim 0.972,
NK_CD56bright 0.871, cDC2 0.883, pDC 1.000, CD4_naive 0.933, CD4_TCM 0.845, CD4_TEM 0.573, Treg 0.577 (only 22 dev
cells), CD8_naive 0.957, CD8_TEM 0.890, MAIT 0.875, gdT 0.770.

## Remaining weaknesses
- **CD4 TCM vs CD4 TEM** is the largest source of error (about 100 cells each way on dev). The two form a
  continuum, and the authors drew the line partly using surface protein, which this model can't see. Moving the bias
  only trades one direction of error for the other.
- **Treg**: the defining genes (FOXP3, IL2RA, CTLA4) often go undetected in 3' data, so Tregs are partly confused
  with CD4 naive/TCM. The test set has relatively more Tregs than dev (115 vs 805 TCM, against 22 vs 490 on dev),
  so test precision should be better than on dev.
- **γδ T** is confused with NK dim, CD8 TEM and MAIT. These cells share a cytotoxic programme, and NK cells also
  transcribe TRDC.
- The biases were chosen partly from dev confusion matrices, with the test set's class mix in mind. The dev figures
  are therefore slightly optimistic.

## Files
- `weights.py`: the model.
- `sim.py`: a sanity check, run with `python3 run.py sim.py`. It draws synthetic cells from my own centroid table
  and checks that the classifier recovers them, and prints logit margins so I could size the biases. It is a test
  only; nothing is fitted.
- `genecheck.py`: checks that every table gene appears in `features.txt` (all do).
