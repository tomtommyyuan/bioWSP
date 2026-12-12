# Final model: hand-set linear detector of BCR/FcR cross-linking

## Model
Linear only, with no hidden layer. Only the `BCR-XL` row of `W0` is non-zero, so

    score = -1.0*pBtk + 0.5*pS6 + 0.2*pPlcg2 + 0.2*pErk - 1.5

(inputs are the asinh(v/5) values). The bias only moves the score > 0 cut-off. It has no effect on AUROC.

## Why I expect it to work
- **pS6** (positive): S6 phosphorylation through PI3K/mTOR/S6K is the main sustained readout 30 min after BCR
  cross-linking in B cells. Fc-receptor engagement on myeloid cells should push it up as well. It is the best-known
  marker for this stimulation in this dataset.
- **pPlcg2, pErk** (small positive): the proximal BCR signalosome (Syk/Btk → PLCγ2) and Ras/MAPK. They only respond
  in the B cells and myeloid cells that take part, so they get small weights. That keeps the variance they add from
  the other cell types, mostly T cells, low.
- **pBtk** (strong negative): I first gave pBtk a positive weight, since Btk is activated downstream of the BCR. On
  its own, pBtk scored a dev AUROC of 0.28, so in this data the signal is clearly *lower* in cross-linked samples,
  and lower across many cells, not only B cells. This sign comes from a dev probe, not from my prior knowledge. It is
  the strongest single input. I only vaguely remember a reported drop in pBtk after BCR-XL in this dataset. A
  possible cause is that the epitope is lost or masked after stimulation, but I haven't checked this.
- Some markers were left out because they hurt on dev: T-cell-proximal markers (pZap70, pSlp76, pLat), pp38, pSHP2,
  pAkt, pNFkB and the STATs. They don't help on most cells, and they add variance between cell types. Most PBMCs are
  T cells, which don't respond.

## Dev results (one donor, 20,505 cells). All 10 allowed evaluations were used:
| # | model | AUROC |
|---|-------|-------|
| 1 | prior linear: all BCR-pathway markers positive, pBtk +0.4 | 0.536 |
| 2 | pS6 only | 0.636 |
| 3 | pBtk only (+) | 0.281 → so −pBtk ≈ 0.72 |
| 4 | −pBtk + 0.5 pS6 | 0.755 |
| 5 | #4 + small positive weights on 8 other pathway markers | 0.703 |
| 6 | −pBtk + 0.8 pS6 | 0.746 |
| 7 | #4 + 0.2 × (pStat1, pStat3, pStat5) as a cell-size normaliser | 0.736 |
| 8 | #4 + 0.2 pPlcg2 + 0.2 pErk | **0.765** |
| 9 | #8 + 0.15 pAkt + 0.15 pNFkB | 0.739 |
| 10 | final `weights.py` (same weights as #8) | **0.7646** (acc 0.640, sens 0.177, spec 0.970, 9.1% predicted positive) |

The bias of −1.5 is conservative, so few cells are called positive. Accuracy could rise with a smaller cut-off, but
AUROC, the target, is unchanged. Choosing among about 10 hand-written variants on one donor overfits a little, so
the test AUROC may be slightly lower than 0.765. No weights were fitted.
