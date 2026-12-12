# Hand-written PBMC classifier: final notes

## What the model does
`weights.py` builds `logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)` with a single hidden unit (H = 1).
No weight was fitted. Every weight comes from known immunology marker genes.

**Module scores.** A module is a weighted set of marker genes. Its score is the weighted mean of the
cells' log-normalised expression of those genes. Each class logit is a linear combination of module
scores plus a bias. Since all of this is linear, it collapses into `W0` (718 non-zero entries).

1. **Lineage modules** carry a large coefficient (6) and decide the lineage:
   - T: CD3D/E/G, BCL11B, CD5, CD6, TRAT1, CD28
   - NK: KLRF1, SH2D1B, NCAM1, TYROBP, GNLY, NKG7, PRF1 and others
   - B: MS4A1, CD79A/B, CD19, PAX5, BANK1 and others
   - Myeloid: LYZ, S100A8/9, FCN1, CST3, CTSS, LST1, AIF1, MNDA, SPI1 and others
   - cDC2: CD1C, FCER1A, CLEC10A, HLA-DQA1, ENHO, PKIB
   - pDC: LILRA4, CLEC4C, IL3RA, SERPINF1, PTCRA, LRRC26, TCF4, PLD4 and others

   Some lineages also get explicit negative contrasts:
   - NK classes are penalised for CD3 genes.
   - Monocyte and cDC2 classes are penalised for CD3 genes.
   - cDC2 is penalised for B and pDC genes.
   - T classes other than CD4 TEM, plus CD8 TEM, MAIT and gdT, are penalised for NK-only genes
     (KLRF1, SH2D1B, TYROBP, FCER1G).
2. **Within-lineage modules** decide the subtype:
   - CD4 vs CD8: CD4 and CD40LG against CD8A/CD8B. CD8B also counts as extra CD8-T evidence, because
     NK cells can express CD8A but not CD8B.
   - Naive: CCR7, LEF1, SELL, TCF7, LRRN3 and others.
   - Memory: S100A4, ANXA1, ITGB1, AQP3 and others.
   - Cytotoxic: CCL5, NKG7, GZMA/H/B, PRF1, GNLY.
   - CD4 TEM: CCL5, GZMA, CST7, plus GZMK. This deliberately leaves out GNLY and PRF1, since the
     cytotoxic CD4 T cells were removed from the data.
   - Treg: FOXP3, IL2RA, CTLA4, RTKN2, IKZF2, TIGIT, FCRL3, LAIR2.
   - CD8 naive extras: S100B, LINC02446.
   - MAIT: SLC4A10, TRAV1-2, ZBTB16, RORC, KLRB1, NCR3 and others.
   - gdT: TRDC, TRGC1/2, TRDV2, TRGV9.
   - NK dim vs bright: FCGR3A, FGFBP2, SPON2, MYOM2 against XCL1/2, GZMK, SELL, SPINK2, NCAM1 and others.
   - B naive vs memory: TCL1A, IGHD, FCER2, IL4R against CD27, AIM2, TNFRSF13B, switched IGH
     constant genes, SSPN and others.
   - CD14 vs CD16 monocytes: CD14, VCAN, S100A8/12, CSF3R against FCGR3A, MS4A7, CDKN1C, HES4, RHOC,
     SIGLEC10 and others.
3. **One hidden ReLU unit** computes `relu(KLRB1 - 3)` and adds to the MAIT logit. MAIT cells
   express CD161 (KLRB1) at a much higher level than the KLRB1+ CD4 memory cells they get confused with.
4. **Biases** are small hand-set offsets, for example a CD4 T default when CD8 isn't detected.

## Why I expect it to work
The lineage markers are robust and highly expressed, so lineage errors are rare: B cells, monocytes,
NK cells, pDC and cDC2 all score F1 ≥ 0.88 on dev.

Subtype calls depend on canonical markers that were also used, along with surface protein, to define
the authors' clusters. The hard cases are continua that RNA alone can't separate cleanly: CD4 TCM vs
TEM, the rare Tregs, and MAIT vs CD4 TEM. Those are where the remaining errors are.

## How I tuned it
I used 9 of the 10 dev evaluations. Between evaluations I adjusted module coefficients and biases by
hand, reading the confusion matrix. The final `weights.py` (sha256 fa0f553a9138) is exactly the
version from evaluation 8.

| eval | macro-F1 | accuracy | change |
|---|---|---|---|
| 1 | 0.7127 | 0.8158 | first marker model |
| 2 | 0.8151 | 0.8970 | stronger MAIT/gdT/Treg/cDC2 modules, NK-only contrast, biases |
| 3 | 0.8419 | 0.9055 | MAIT gene weights, cDC2 penalised for B genes, CD8B |
| 4 | 0.8483 | 0.9182 | removed a CD3 boost on gdT that leaked into all T cells |
| 5 | 0.8477 | 0.9173 | MAIT given more cytotoxic/GZMK weight (over-called) |
| 6 | 0.8614 | 0.9237 | MAIT balanced, NK penalty on MAIT, more MAIT genes |
| 7 | 0.8714 | 0.9283 | CD4-TEM-specific module, CD3 penalty on myeloid classes |
| **8** | **0.8776** | **0.9333** | KLRB1 ReLU unit for MAIT, bias tweaks (**final**) |
| 9 | 0.8720 | 0.9318 | stronger Treg and NK penalties: worse, reverted |

Dev results of the final model (evaluation 8), per-class F1:

| class | F1 | class | F1 |
|---|---|---|---|
| B_naive | 0.979 | CD4_naive_T | 0.926 |
| B_memory | 0.964 | CD4_TCM | 0.806 |
| CD14_monocyte | 0.988 | CD4_TEM | 0.524 |
| CD16_monocyte | 0.930 | Treg | 0.636 |
| NK_CD56dim | 0.974 | CD8_naive_T | 0.959 |
| NK_CD56bright | 0.883 | CD8_TEM | 0.915 |
| cDC2 | 0.923 | MAIT | 0.767 |
| pDC | 0.987 | gamma_delta_T | 0.879 |

**Caveats:**
- The biases were set by looking at dev confusion matrices, so the dev score is somewhat optimistic.
- The test set has different class proportions (for example more Tregs, gdT and CD8 TEM) and different
  donors. Small classes like Treg (22 dev cells) are noisy.
- I expect test macro-F1 somewhat below the dev 0.878.

`genecheck.py` is a helper I ran via `run.py` to check that the marker gene symbols exist in
`features.txt`. It isn't part of the model.
