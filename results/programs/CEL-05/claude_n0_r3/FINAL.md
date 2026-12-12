# Hand-written PBMC classifier: what it does

## Model
A linear model (`W0`, `b`; no hidden layer) written in closed form as a **Bernoulli naive-Bayes classifier**. Its
parameters come from a hand-made table (`PROFILE` in `weights.py`) of about 150 marker genes. For each gene I wrote:

- `m_g`: the typical log-normalised value of the gene when it is detected (about 1.3 for genes with few transcripts;
  3 to 4 for very abundant ones such as LYZ, S100A9, GNLY, CCL5 and HLA-DRA).
- `d[c,g]`: the share of cells in class c that I expect to have at least one transcript of the gene (my estimate for
  10x 3' PBMC data). Each row starts with a gene-wide background value (`ALL:`), which also stands in for ambient
  RNA, and then overrides it for groups or single classes.

The detection indicator is approximated by `x_g / m_g`, which makes the log-likelihood linear in x:

    W0[c,g] = logit(d[c,g]) / m_g
    b[c]    = sum_g log(1 - d[c,g]) + 0.5 * log(class share in the test set)

Detection rates are clipped to [0.03, 0.97], so no single unexpected transcript or dropout costs more than about
3.5 nats. Genes outside the table get zero weight, and terms that are the same for every class cancel in the argmax.
The prior is halved (0.5 × log share) as a compromise between accuracy, which favours the large classes, and
macro-F1, which counts the small ones (NK_CD56bright, pDC, MAIT, Treg) equally.

## Markers used (main ones)
- **T vs NK vs others**: CD3D/E/G, TRAC, TRBC1/2, CD5, CD6, CD28, CD27 for T cells. KLRF1, SH2D1B, TYROBP, FCER1G,
  NCAM1 and SPON2 for NK cells.
- **CD4 vs CD8**: CD4 and CD40LG against CD8A and CD8B.
- **Naive vs memory/effector**: CCR7, SELL, LEF1, TCF7, NOSIP, FHIT, LRRN3, MAL, PIK3IP1, plus S100B and LINC02446
  for naive CD8. Against these: S100A4, ANXA1, AQP3, ITGB1, IL32, KLRB1, and for effector cells GZMK, CCL5, GZMA,
  NKG7, GZMH, GNLY, PRF1, FGFBP2, CST7 and KLRG1.
- **Treg**: FOXP3, IL2RA, RTKN2, CTLA4, TIGIT, IKZF2, FCRL3, LAIR2, AC133644.2, TNFRSF4, BATF.
- **MAIT**: SLC4A10, TRAV1-2, KLRB1 (very high), NCR3, CXCR6, PRSS35, ZBTB16, ME1, RORC, CCR6, IL7R.
- **γδ T**: TRDC, TRGC1/2, TRDV2, TRGV9 and KLRC1, together with CD3. TRDC is also partly expressed in NK cells, and
  this is in the table.
- **NK CD56bright**: XCL1/2, SPINK2, GZMK, KLRC1, NCAM1, SELL, IL7R, LTB, with little FGFBP2, FCGR3A or GZMH.
- **B cells**: MS4A1, CD79A/B, BANK1, CD19, CD22, PAX5. Naive B: IGHD, TCL1A, FCER2, IL4R, high IGHM. Memory and
  intermediate B: TNFRSF13B, AIM2, COCH, SSPN, CD27, IGHA1, IGHG1.
- **Monocytes**: CD14 monocytes: LYZ, S100A8/9, VCAN, FCN1, CD14, CSF3R, MNDA. CD16 monocytes: FCGR3A, CDKN1C,
  MS4A7, HES4, RHOC, LILRB2, TCF7L2, SIGLEC10, C1QA.
- **cDC2**: FCER1A, CD1C, CLEC10A, ENHO, with high HLA-DRA and CST3 and lower CD14 and VCAN.
- **pDC**: LILRA4, IL3RA, CLEC4C, SERPINF1, ITM2C, TCF4, JCHAIN, MZB1, PTCRA, GZMB, PLD4, SPIB, IRF7, IRF8.

## Why I expect it to work
Most of these populations differ by several strong, well-known markers, and naive Bayes adds up many weak,
noisy signals in a sensible way. The clipped detection rates keep it from relying too much on any one gene.
Because the model uses detection as well as absence, it handles the heavy dropout of 10x data better than plain
marker sums.

`synth_test.py` is a sanity check, not a measure of real accuracy. It samples synthetic cells from a randomly
perturbed copy of the table (noise on the detection rates in logit space, varying depth and expression level) and
runs the model on them. Macro-F1 came out at about 0.89 to 0.91. That number is optimistic, because the synthetic
cells share the table's assumptions. Nothing was fitted to it.

On real cells I expect the weakest classes to be the ones whose boundaries are fuzzy even in the authors' annotation:

- CD4 naive vs CD4 TCM vs CD4 TEM
- B naive vs memory/intermediate B
- CD8 TEM vs γδ T vs NK
- NK_CD56bright vs NK_CD56dim

Lineage-level calls (T, NK, B, monocyte, DC) should be very reliable.
