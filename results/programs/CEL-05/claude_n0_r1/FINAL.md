# Hand-written PBMC classifier: what it is and why it should work

## What the model does
`weights.py` is a **linear model** (no hidden layer). It is a Gaussian linear discriminant built from a table of
expression levels I wrote by hand. Nothing in it was fitted to data.

1. **Profile table (`PROFILE`)**: 166 marker genes. For each gene and each of the 16 classes, the table gives the
   value of x = ln(1+1e4·count/total) I expect on average in that class, zeros included. The numbers come from what
   I know about PBMC scRNA-seq: the Azimuth/Hao et al. marker lists and standard immunology. Each row has a
   default value, group values (B, monocyte, NK, DC, T, CD4, CD8) and values for single classes. The genes cover:
   - **Lineage**: T (CD3D/E/G, TRAC, TRBC1/2, BCL11B, CD5/6, LCK), NK/cytotoxic (GNLY, NKG7, KLRD1, KLRF1, PRF1,
     GZMA/B/H, FGFBP2, SPON2, SH2D1B), B (MS4A1, CD79A/B, BANK1, PAX5, CD19, CD22, VPREB3, FCRLA), monocyte
     (LYZ, S100A8/9/12, FCN1, VCAN, CD14, CST3, CTSS, AIF1, LST1), DC (FCER1A, CD1C, CLEC10A, ENHO, HLA-DQA1;
     pDC: LILRA4, IL3RA, SERPINF1, CLEC4C, PLD4, TCF4, IRF8, JCHAIN, MZB1, PTCRA, LAMP5, SPIB).
   - **Within-lineage splits**:
     - naive vs memory B: IGHD, IGHM, TCL1A, IL4R, FCER2, PLPP5, YBX3 vs AIM2, TNFRSF13B, SSPN, COCH, LINC01857,
       CD27, IGHA/IGHG, CRIP1
     - CD14 vs CD16 monocytes: CD14, VCAN, S100A12, CSF3R vs FCGR3A, MS4A7, CDKN1C, HES4, SMIM25, LYPD2, RHOC,
       CX3CR1, TCF7L2
     - CD56-dim vs CD56-bright NK: FGFBP2, FCGR3A, GZMB/H, SPON2 vs NCAM1, XCL1/2, SPINK2, KLRC1, GZMK, SELL, KIT
     - naive vs TCM vs TEM T cells: CCR7, LEF1, TCF7, SELL, MAL, FHIT, LRRN3, PIK3IP1 vs ITGB1, AQP3, ANXA1,
       S100A4, IL32, VIM vs GZMK, CCL5, NKG7, GZMA, KLRB1
     - Treg: FOXP3, RTKN2, IL2RA, CTLA4, TIGIT, IKZF2, FCRL3, LAIR2
     - CD4 vs CD8: CD4, CD40LG vs CD8A/B, S100B, LINC02446, CRTAM
     - MAIT: KLRB1 high, SLC4A10, TRAV1-2, ZBTB16, CCR6, RORC, IL18RAP, NCR3, CXCR6, PRSS35, DPP4
     - γδ T: TRDC, TRGC1/2, TRDV2, TRGV9, TRDV1, plus low TRAC/TRBC
2. **Variance rule**: each class/gene variance comes from a fixed formula for zero-inflated count noise,
   `0.15 + 1.1·mu·exp(-mu/2)`. The 0.15 floor stands in for ambient RNA and stray counts. The per-gene variance s²
   is the average of the mean and the maximum of these class variances. Using the maximum keeps a marker that
   belongs to a single class from getting an extreme weight.
3. **Discriminant**: `W0[c,g] = mu[c,g]/s²_g` and
   `b[c] = -Σ_g mu[c,g]²/(2 s²_g) + 0.5·log(prior_c)`. The priors are the test-set class frequencies from TASK.md.
   I halved the log-prior so it doesn't swamp the rare classes, since the score is macro-F1. Genes outside the
   table get weight 0.

## Why I expect it to work
- Gaussian LDA is the log-likelihood-ratio classifier for this profile model. When two classes compare, only genes
  whose expected levels differ contribute, and each gene's contribution is centred at the midpoint of the two class
  means. So genes expressed in every T cell, for example, do not affect the TCM-vs-naive call.
- Each split rests on several markers, not one. That matters with 10x 3' data, where a single marker is often not
  detected (dropout).
- Lineages differ by large, well-established programs (CD3/TCR, cytotoxic genes, B-cell receptor genes, myeloid
  S100/LYZ genes, HLA class II), so lineage errors should be rare.

## Synthetic check (no real data)
`sim.py`, run through `python3 run.py sim.py`, simulates cells from my own profiles. It adds noise the model does
not know about: negative-binomial counts, varying sequencing depth, per-donor gene shifts, 2% ambient RNA, and cells
mixed partway toward a neighbouring class. On this synthetic set the model scores macro-F1 ≈ 0.87 and accuracy
≈ 0.90. Because the cells come from the same profiles as the model, this only shows the model is internally
consistent; it is not an estimate of the real score. I used it only to check behaviour, not to choose weights.

## Expected weak spots
These are the classes the authors separated partly with surface protein, which the model cannot see:
- CD4 naive vs CD4 TCM
- CD4 TCM vs Treg
- CD8 TEM vs γδ T vs NK-CD56dim
- naive vs intermediate/memory B
- CD14 monocytes vs cDC2

The expression levels are my estimates; where the real data differs from them, accuracy will drop mainly on the
small classes (NK-CD56bright, Treg, MAIT, pDC).
