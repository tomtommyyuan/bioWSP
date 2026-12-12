# Final model: hand-set linear detector of BCR/FcR cross-linking

## What it does
A linear model with no hidden layer (`W0`, `b` only). The score is `logits[BCR-XL] - logits[Reference]`:

    score = 0.5 pS6 + 0.2 pPlcg2 + 0.2 pErk + 0.2 pAkt
          - 0.8 pBtk - 0.7 pNFkB - 0.5 pp38 - 0.2 (pStat1 + pStat3 + pStat5) + 0.3

pZap70, pSlp76, pLat and pSHP2 get weight 0. The +0.3 bias only moves the score-0 cut-off. It does not change the ranking, so it does not change AUROC.

## Why I expect it to work
- **pS6 up.** S6 is phosphorylated by mTOR/S6K and Erk-RSK, and it is the classic strong 30-minute readout of BCR
  cross-linking in B cells. It also rises through Fc receptors in myeloid cells. **pPlcg2, pErk and pAkt** are the
  direct BCR/FcR downstream arms, so they get small positive weights.
- **pBtk, pNFkB and pp38 down.** These epitopes are lower in the cross-linked sample across the whole cell population.
  T cells are most of the PBMCs and do not carry a BCR, yet these shifts show up across all cells. That is what lets the
  score separate cells well beyond the B-cell fraction, because every cell carries its sample's label. My
  biology-only first guess (all signalling markers up) missed these drops completely.
- The ITAM adaptors (pZap70, pSlp76, pLat) and pSHP2 did not help. They are left at 0.

## How the weights were chosen (dev evaluations, AUROC on the 20,505 dev cells)
| # | score | AUROC |
|---|-------|-------|
| 1 | prior: all BCR-pathway markers positive | 0.517 |
| 2 | pS6 alone | 0.636 |
| 3 | pBtk alone | 0.281 (i.e. strongly down) |
| 4 | pPlcg2 alone | 0.551 |
| 5 | pNFkB alone | 0.319 (down) |
| 6 | pp38 alone | 0.364 (down) |
| 7 | pS6, pPlcg2 up; pBtk, pNFkB, pp38 down | 0.807 |
| 8 | #7 plus -0.3 on pZap70/pSlp76/pLat/pSHP2 | 0.790 (rejected) |
| 9 | #7 plus +0.2 pErk/pAkt, -0.2 on Stats | 0.810 |
| 10 | #9 plus bias +0.3 (final) | **0.810**, accuracy 0.735, sensitivity 0.560, specificity 0.861, predicted positive 31.4% |

I used the dev runs only to choose the signs and to pick among a few sets of hand-written weights. Nothing was
fitted. The magnitudes are round numbers that roughly follow each marker's single-marker effect size.

## Caveats
- The dev set is one donor. The per-marker shifts may be weaker or stronger in the 3 test donors.
- The gain from the Erk/Akt/Stat terms (+0.003) is within noise.
- With score > 0 the model still under-calls BCR-XL (31% predicted positive against 42% actually positive). Only
  accuracy, sensitivity and specificity depend on this cut-off. AUROC does not.
