# RBFOX2 eCLIP: hand-written model

## What the model does
`weights.py` builds 15 filters. Each one either matches an exact k-mer (one-hot weights with a bias of
-(k-1), so the relu output is 1 only for an exact match) or measures how much of the window is one letter.
All weights go to the `bound` row of `V`. Nothing was trained.

1. **The RBFOX recognition element, (U)GCAUG.** The RRM of RBFOX1/2/3 binds UGCAUG with very high
   specificity, and this is the main known signal.
   - UGCAUG anywhere in the window (max pool): +2.0. Each UGCAUG (mean pool rescaled to a count): +1.0.
   - GCAUG core (max): +1.5. Each GCAUG: +0.7. GCAUG within positions 25–72, near the peak centre: +0.8.
2. **Lower-affinity secondary sites** (GCACG, GCUUG, GUAUG), weighted less: about 0.1–0.5 per site, plus a
   presence term for GCACG.
3. **Sequence context**, which breaks ties among the roughly 60% of windows that have no GCAUG:
   - Fraction of G: +7. Fraction of U: +2.5. Fraction of A: −1.8.
   - Counts of GUG (+0.08 each), UGU (+0.04 each) and GGG (+0.05 each).

   Bound RBFOX2 eCLIP peaks sit in G/GU-rich sequence, which fits its binding in intronic GU-rich flanks
   and with the LASR complex. They are poorer in A than covered but unenriched RNA.
4. `b = [0, -3.5]` is only a threshold. It changes sensitivity and specificity, not the ranking.

## Why I expect it to carry over to HepG2 and new genes
The features are properties of the protein's RNA specificity: the GCAUG motif family plus a broad
composition preference. None of them is specific to a gene or a cell line. With only a few
hand-picked numbers, there is little room to overfit the dev set.

## Dev results (`eval_dev.py`, 8 of 10 runs used)
| Run | Change | AUPRC | AUROC |
|---|---|---|---|
| 1 | motifs only (UGCAUG/GCAUG + secondary sites) | 0.386 | 0.645 |
| 2 | + G+U fraction | 0.434 | 0.692 |
| 3 | G fraction alone instead | 0.436 | 0.697 |
| 4 | G +4, U +1.5, A −1 | 0.443 | 0.703 |
| 5 | composition weights scaled up (G 7, U 2.5, A −1.8) | 0.448 | 0.705 |
| 6 | + GUG / UGU counts | 0.454 | 0.711 |
| 7 | stronger, more central GCAUG weighting (reverted) | 0.452 | 0.710 |
| 8 | **final**: run 6 + GGG count | **0.456** | **0.712** |

Random ranking gives an AUPRC of about 0.20. I added the threshold offset after run 8 and did not re-score
it on dev. A constant offset can't change AUROC or AUPRC, but it does change sensitivity and specificity,
which I have no dev figures for (runs 2–8 had b = 0, so every window was called bound). I left 2 dev runs
unused.
