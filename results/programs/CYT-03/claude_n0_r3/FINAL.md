# Hand-set BCR/FcR-XL detector

## What the model does
`score = logit[BCR-XL] - logit[Reference]` is the sum of three parts. All the weights are written by hand in `weights.py`. None were fitted.

1. **Linear part (weak, monotone evidence):** pS6 0.5, pPlcg2 0.45, pErk 0.4, pAkt 0.3, pp38 0.2, pSlp76 0.2,
   pZap70 0.15, pNFkB 0.05. All other markers get 0.
2. **Convex ReLU terms (H = 11 hidden units):** these reward values above roughly resting levels. The units are
   pS6 > 2 and > 3.5, pPlcg2 > 1 and > 2, pErk > 1 and > 2, pAkt > 2, pp38 > 1.5 and pSlp76 > 1.5.
3. **Conjunction units:** `relu(0.5 pS6 + pPlcg2 + pErk + 0.5 pAkt - 4)` and `relu(pS6 + pPlcg2 - 3.5)`. They score
   a cell higher when several nodes of the BCR pathway are high in that cell at the same time.
4. **Constant offset of -1.6:** this puts resting cells below 0. It does not change the AUROC.

## Why I expect it to work
- Cross-linking surface Ig activates Syk, then BLNK/Btk, then PLCγ2. That leads to Ras→Erk and PI3K→Akt→mTOR→S6, plus
  p38. In this data set the best-known strong response is pS6 in B cells. pPlcg2, pErk and pAkt also rise. The
  pSlp76 antibody cross-reacts with BLNK and pZap70 (Y319) with Syk (Y352), so both carry a smaller B-cell signal.
  The cross-linking antibodies can also engage Fc receptors on monocytes, which adds p38, Erk and S6 signal.
- Stat1/3/5, Lat and SHP2 should not move after 30 min of Ig cross-linking, so I gave them no weight. I am unsure
  which way pBtk and pNFkB change in this data, so they get zero or near-zero weight.
- Every cell carries its sample's label, so only responding cells can be told apart: mainly B cells, plus some
  myeloid cells. T and NK cells are most of the cells and do not respond, so they cannot be separated. The model
  therefore puts cells with high pathway activity at the top of the ranking. Threshold and conjunction terms do this
  more selectively than a plain sum. That matters because monocytes at rest have fairly high pS6, and needing
  pPlcg2 and pErk as well helps keep those reference cells down.
- I tested the model only on cells I made up (`probe.py`), which matched the intended order: T cell at rest -0.8,
  B cell at rest 0.0, monocyte at rest 1.2, cross-linked B cell 6.2.
- **Expected limit:** most PBMCs do not respond, so the AUROC can only go modestly above 0.5. I expect about
  0.6–0.7, driven by the B cells and myeloid cells.
