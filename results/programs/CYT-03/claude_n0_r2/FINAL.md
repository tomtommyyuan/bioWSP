# BCR/FcR-XL detector: hand-set weights

## What the model does
The score is `logit[BCR-XL] - logit[Reference]`, made of two parts:

1. **A linear sum of the markers that respond to B-cell / Fc-receptor cross-linking**, weighted by how strongly
   and how reliably I expect each one to rise after 30 minutes:
   - pS6 1.0: the largest and most reliable shift in this dataset (mTOR/RSK, downstream of BCR).
   - pPlcg2 0.8: a direct, proximal BCR substrate.
   - pErk 0.55 and pAkt 0.45: the Ras/MAPK and PI3K branches.
   - pZap70 0.3: the antibody also detects Syk.
   - pp38 0.25.
   - pBtk 0.2, and pSlp76 0.2 (the antibody also detects BLNK).
   - pNFkB 0.15 and pSHP2 0.15.

   pStat1, pStat3 and pStat5 (cytokine/JAK read-outs) and the T-cell-only pLat get weight 0. They would only add
   variation between cell types at baseline.
2. **Three ReLU "conjunction" units** that add to the score only when several BCR read-outs are high in the same
   cell: pS6 + 1.5·pPlcg2 + pErk > 4; Syk/Btk/BLNK/PLCg2 together; and pS6 + pAkt + 0.7·pErk > 3.5. This favours
   cells that are actually responding over cells with one marker high at rest. Resting monocytes, for example,
   have high baseline pS6.

The bias sets the `score > 0` cut slightly above the typical cell, so it does not call most cells positive.
That cut only affects accuracy and sensitivity, not AUROC.

## Why I expect it to work (and its limit)
Every cell inherits its sample's label, but only B cells (and, through FcR, some monocytes/DCs) respond. Most
other cells look the same in both conditions. A good score therefore needs to rank the cells that responded
above all others, and that is what the model is built to do. The weights concentrate on the strongest known
read-outs: the S6, PLCg2, Erk and Akt shifts in B cells that are the main differential signal in Bodenmiller
BCR-XL. This keeps noise from non-responding cells low.

Since B cells are a minority of PBMCs, I expect a moderate AUROC: clearly above 0.5, but far from 1. Most cells
in both classes are indistinguishable by design.

`python3 check.py` passes: the shapes and values are valid. No real data was used, and none was available to
measure performance.
