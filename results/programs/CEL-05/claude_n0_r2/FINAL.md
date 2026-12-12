# Final model: hand-set marker-gene linear classifier

`weights.py` builds a **linear** model (`logits = W0 @ x + b`, no hidden layer). No weight was fitted to data.
It uses 220 marker genes (all are in `features.txt`); every other gene gets weight 0.

## Structure
The weights are built from 24 hand-written **components**. Each component is a weighted sum of the
log-normalised expression of a few marker genes, with gene weights of about 0.3 to 1.5. Each class logit is a
hand-chosen combination of components plus a bias:

| level | components (key markers) |
|---|---|
| lineage | T (CD3D/E/G), αβ TCR (TRAC, TRBC1/2, CD5, CD6), NK (KLRF1, SH2D1B, NCR1, KIRs, FCER1G), B (MS4A1, CD79A/B, BANK1, PAX5…), myeloid (LYZ, CST3, AIF1, LST1, SPI1…), pDC (LILRA4, CLEC4C, IL3RA, PTCRA, TCF4…), cDC2 (CD1C, FCER1A, CLEC10A, CD1E…) |
| monocytes | CD14 (S100A8/12, VCAN, CD14, CSF3R…) vs CD16 (FCGR3A, MS4A7, CDKN1C, HES4, LYPD2, VMO1…) |
| T subsets | CD8-vs-CD4 axis (CD8A, CD8B vs CD4, CD40LG), naive (CCR7, LEF1, SELL, LRRN3, ACTN1…), memory (ANXA1, S100A4, ITGB1, AQP3…), effector (GZMK/A/H, CCL5, NKG7…), strong cytotoxicity (GZMH, GNLY, GZMB, PRF1, FGFBP2), Treg (FOXP3, RTKN2, IL2RA, CTLA4, IKZF2, low IL7R), CD8-naive (CD248, LINC02446, S100B, NELL2), MAIT (SLC4A10, TRAV1-2, KLRB1, ZBTB16, RORC…), γδ (TRDC, TRGC1/2, TRDV1/2, TRGV9…, minus CD8B) |
| NK subsets | CD56-dim (FCGR3A, FGFBP2, SPON2, MYOM2, KIRs) vs CD56-bright (XCL1/2, SPINK2, NCAM1, KLRC1, GZMK, SELL…) |
| B subsets | naive (TCL1A, IGHD, FCER2, IL4R) vs memory/intermediate (TNFRSF13B, CD27, AIM2, SSPN, COCH, IGHA/IGHG…) |

Classes that are easy to confuse use the **same coefficient** on the components they share. Those terms cancel
when the two logits are compared, so only the markers that differ decide between them:
- All αβ T classes share the T and αβ terms. NK classes get large negative weights on CD3 and the αβ TCR, so an NK
  cell's NK logit wins over every T logit, even though both have cytotoxic genes.
- NK classes and effector T classes have the same weight on the effector term. NK vs CD8 TEM is therefore decided by
  NK-specific receptors and the absence of CD3 or TCR, not by granzyme levels.
- Inside T cells, naive, TCM and TEM sit at different positions along the naive, memory and effector axes. The CD8
  classes add `1.5·(CD8A + 1.2·CD8B − 0.8·CD4 − 0.8·CD40LG)` and a negative bias, so a CD4 class wins when CD8 is
  absent.
- The biases favour the large classes at ambiguous boundaries (for example NK-bright −4 against NK-dim, CD4 TCM
  slightly against CD4 naive). Treg, MAIT and γδ T need their specific markers before they can win.

## Checks
- `python3 check.py` passes: W0 is (16, 33538) with 727 non-zero entries.
- `genecheck.py` confirms all 220 marker genes are present.
- `sim.py` makes synthetic cells from my own hand-written expected UMI counts per class, with negative-binomial noise
  and varying depth. On these the model reaches macro-F1 of about 0.97. This only shows the weights have sensible
  scale and sign. The synthetic profiles come from the same assumptions as the model, so this number is optimistic
  and is not a prediction of the test score. Nothing was fitted to the simulation; I changed two hand-set terms after
  looking at it (the cytotoxicity term for CD8 TEM and the CD4 TCM bias).

## Expected weaknesses
- Boundaries that are continuous in RNA are the hardest: CD4 naive vs TCM, TCM vs TEM, and naive vs intermediate
  B. The authors drew these partly with surface protein (CD45RA/RO and others), which this model cannot see.
- Treg recall depends on FOXP3, RTKN2 and IL2RA being detected, and these genes often drop out.
- MAIT vs KLRB1-high CD4 or CD8 TEM, and DC3-like cDC2 vs CD14 monocytes, may be mixed up somewhat.

Lineage-level calls (B, T, NK, monocytes, DCs) should be very reliable, so most of the errors should fall at the
subset boundaries above.
