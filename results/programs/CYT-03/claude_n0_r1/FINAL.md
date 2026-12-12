# Hand-set BCR/FcR-XL detector

## What the model does
score = logit[BCR-XL] − logit[Reference]. All weights are in the BCR-XL row and the Reference row is zero.

- **Linear part** (adds small graded credit): pS6 +0.6, pPlcg2 +0.4, pErk +0.3, pp38 +0.2, pAkt +0.2,
  pZap70 +0.1, pBtk +0.05, pNFkB +0.05, bias −1. pStat1/3/5, pSHP2, pSlp76 and pLat get zero weight. The
  reason is that these are cytokine or T-cell pathways, and B-cell receptor cross-linking does not act on them
  within 30 minutes.
- **Four ReLU hinge units** (H = 4), which reward clearly activated cells:
  1. pS6 above 2 (output weight 1.0)
  2. pS6 above 3 (output weight 0.6)
  3. a combined B-cell activation level, 0.5·pS6 + 0.5·pPlcg2 + 0.3·pErk + 0.2·pp38 + 0.2·pAkt, above 2
     (output weight 0.8)
  4. pPlcg2 above 1.5 (output weight 0.4)

## Why I expect it to work
- Cross-linking anti-IgM/IgG/κ/λ antibodies starts the B-cell receptor cascade: Syk, then Btk/BLNK, then PLCγ2,
  then Ras–Erk and p38, plus PI3K–Akt–mTOR–S6K, which phosphorylates S6. In the Bodenmiller BCR-XL data, the
  largest and best-known difference is a strong rise of pS6 in B cells. Smaller rises in pPlcg2, pErk, pp38 and
  pAkt come next. FcR engagement on monocytes and dendritic cells pushes their pS6, Erk and p38 signals in the
  same direction.
- Most cells are T and NK cells, which barely respond. Their scores stay low and spread over a narrow range in
  both conditions. Only cells with clearly raised pS6, or several raised pathway markers at once, get high scores,
  and those cells come mostly from the stimulated samples. The hinge units put these cells above the large
  population that does not respond. The small linear terms order the cells in between.
- Weak or uncertain markers get zero or very small weights. Each extra term would add noise to the large group
  of non-responding cells.

## Limitations
- I don't know the exact thresholds on the asinh scale (I set them from the reported range: median 0.3, 99th
  percentile 4.3).
- Cells that don't respond are about equally common in both classes. This caps the possible AUROC well below 1;
  I'd guess the score lands somewhere around 0.65–0.75.
- `python3 check.py` passed, but it only runs random synthetic inputs, so the model has not been tested on any
  real data. The bias was not calibrated, so the accuracy and positive-rate figures at score > 0 may be off even
  if the ranking is good.
