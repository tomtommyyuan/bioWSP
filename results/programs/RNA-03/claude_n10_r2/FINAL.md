# RBFOX2 eCLIP binding model (hand-written, untrained)

## What the model does
The score for `bound` is a sum of 12 filters with hand-set weights (`weights.py`). The `not_enriched` row is all zeros.

**Motif filters** (the RBFOX RRM recognises (U)GCAUG with very high specificity). Each one outputs 1 at an exact
match and 0 otherwise. Match = +1 and mismatch = -1 per position, with bias -(n-1).
| filter | pool | range | coefficient |
|---|---|---|---|
| GCAUG (core site) | max | whole window | 3.0 |
| GCAUG count | mean | whole window | 0.9 × 97 (about 0.9 per extra copy) |
| UGCAUG (best site) | max | whole window | 1.5 |
| GCAUG near the peak centre | max | ±30 nt | 1.5 |
| GCACG (weaker secondary site) | max | whole window | 0.9 |
| GCACG count | mean | whole window | 0.3 × 97 |
| GCAUGU (extended site) | max | whole window | 0.45 |

**Context filters** (width 1 or 3, mean-pooled over the whole window):
- G fraction × 7, U fraction × 5. A and C get 0, so the term rewards G/U-rich and penalises A/C-rich windows.
- GGG density × 10.

**Offset:** b = [0, -6]. This does not change the ranking. It only puts the zero threshold at roughly "has a GCAUG
in a typical context".

## Why I expect it to work
- Windows with GCAUG, and especially UGCAUG or several copies, are the most likely to be real RBFOX2 sites, so they
  rank first. The motif is set by the protein's biochemistry rather than by the cell line, so it should carry over
  from K562 to HepG2 and to unseen genes.
- Many eCLIP peaks have no canonical motif. These include indirect binding through the LASR complex and binding at
  lower-affinity sites. G/U-rich context then gives a useful ordering among them and among the motif windows.
  I added this term by hypothesis and kept it because it raised dev AUPRC from 0.37 to 0.43.

## Dev results (all 10 evaluations used)
| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | motifs only | 0.3666 | 0.6434 |
| 2 | + U fraction (×3) | 0.3992 | 0.6357 |
| 3 | + G fraction (×3) | 0.4303 | 0.6946 |
| 4 | G ×7, U ×5 | **0.4380** | 0.7024 |
| 5 | + centre (±20) G/U fraction | 0.4358 | 0.7016 (reverted) |
| 6 | + GCUUG site | 0.4350 | 0.7003 (reverted) |
| 7 | + GGG density | 0.4364 | 0.7063 |
| 8 | motif weights ×1.5 | 0.4367 | 0.7050 |
| 9 | + extra C penalty | 0.4357 | 0.7048 (reverted) |
| 10 | final: config 8 + offset b | **0.4367** | **0.7050**, sensitivity 0.448, specificity 0.836 |

Runs 4 to 10 differ by less than about 0.003 AUPRC, which is within dev-set noise. I kept the final version for
its slightly higher AUROC and because its weights are the ones I'd most expect to hold up on the test set. Random
ranking scores about 0.20 AUPRC.
