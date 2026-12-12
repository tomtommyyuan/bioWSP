# Hand-written RBFOX2 eCLIP model

## What the model does
`weights.py` builds 13 filters. None of the weights were trained. All of them are set by hand.

**Motif detectors (exact match).** Each matching letter gets +1 and each mismatch gets −4. The bias is −(n−1), so
a filter outputs 1 at a perfect match and 0 otherwise.
- `UGCAUG`: max-pooled over the whole window (+2) and over the central ±30 nt (+1). This is the canonical RBFOX
  site, the strongest and best-known RNA-binding motif of the RBFOX family.
- `GCAUG`: the core pentamer. Max-pooled over the whole window (+2) and the centre (+1), plus a mean-pooled count
  scaled so each extra copy adds +1. Clusters of sites raise binding further.
- `GCACG`: the main secondary RBFOX motif (seen in RNA Bind-n-Seq data). It is present (+0.8) and counted (+0.4
  per copy).
- `GCUUG`, `GAUUG`, `GUUUG`, `GUAUG`: weaker "secondary" sites that RBFOX proteins bind in cells without the full
  GCAUG. Each copy adds +0.15.

**Composition and tie-breaking.**
- Mean over the central ±30 nt of (1 + G + 0.3·U − 0.5·A), weight 6. This rewards G-rich, A-poor centres.
- A count of `GGG` runs over the window, +0.1 per run. RBFOX2 has been reported to bind G-rich RNA as well, and its
  peaks lie in G/GU-rich sequence.

`b = [0, -9]` only moves the decision threshold so that about 40% of windows are called bound. It does not change
the ranking, so it has no effect on AUPRC or AUROC.

## Why I expect it to work
Many RBFOX2 eCLIP peaks contain (U)GCAUG near the crosslink site. The control windows come from the same kinds of
transcript regions, so motif content is the main signal, and nothing in it is specific to a cell line or a gene.
That should carry over to HepG2 and to genes not in the training set. Most windows contain no GCAUG, and for those
the composition term is the only thing that orders them.

## Dev results (9 of 10 evaluations used)
| version | AUPRC | AUROC |
|---|---|---|
| motifs only | 0.3867 | 0.6534 |
| + G/U content (equal) | 0.4216 | 0.6829 |
| + U-weighted content | 0.4110 | 0.6585 |
| + G-weighted content | 0.4247 | 0.6880 |
| + stronger content (×3) and GGG | 0.4337 | 0.6979 |
| + A penalty | 0.4362 | 0.7001 |
| + content ×6 | 0.4375 | 0.7009 |
| without weak secondary motifs | 0.4362 | 0.6993 |
| **final (secondary motifs restored, threshold offset)** | **0.4375** | **0.7009** |

Final: sensitivity 0.652 and specificity 0.667 at the score-0 threshold. A random ranking would give AUPRC 0.20.

The composition weights were picked by comparing a few dev evaluations, so the dev score is slightly optimistic.
The motif part was fixed from prior knowledge before any evaluation.
