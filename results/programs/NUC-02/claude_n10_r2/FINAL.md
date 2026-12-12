# Hand-written splice acceptor detector — final model

`weights.py` has 46 filters. Every weight is a hand-set constant taken from what is known about human 3' splice sites.
Nothing was trained or fitted. Dev AUROC is **0.9819**.

## What the model does
Every feature is computed on both strands. The minus-strand copy is the reverse complement of the forward filter
(rows reversed, columns A,C,G,T reversed), placed at the mirrored position. This handles acceptors of minus-strand
genes, which show up reverse-complemented in the window.

1. **Core acceptor PWM** (32 bp, intron -28..-1 plus exon +1..+4), written as log2-odds:
   - a pyrimidine tract that favours T and C and penalises A and G, strongest at -15..-5;
   - -3 C>T;
   - an invariant **AG** at -2/-1 (+2 for a match, -6 for any other base);
   - a preference for G at exon +1.

   The filter is evaluated at **one fixed position**. relu with bias 0 means a strand adds to the score only when its
   match is positive. This works like a soft max over the two strands.
2. **AG exclusion zone** (38 small filters). Each one fires only when there is an AG at a given position k in -22..-4
   *and* the acceptor AG sits at -2/-1 on the same strand. Each hit lowers the score: by 2 for k ≥ -12 and by 1 further
   upstream. The real acceptor is normally the first AG after the branch point, so AGs in this zone are rare in true
   sites.
3. **Exon composition** at +2..+30: G/C up, T down. It is gated by the same AG anchor (-10 for any mismatch), so it
   only counts for the strand that has the candidate site.
4. **Upstream intron T/pyrimidine richness** at -60..-29 (branch point / distal pyrimidine region). This one is not
   gated, so it has a small weight.
5. **Downstream donor**: the best CAG|GTRAGT match 40–290 bp into the exon, max-pooled and thresholded (bias -7), with
   a small weight. A real acceptor starts an exon, and that exon usually ends at a donor within this range.

The final score is a weighted sum of these pooled features. The weights are 1 for the core PWM and between 0.3 and 0.5
for the extra features. These are hand-set, not fitted. The intercept only moves the decision threshold and has no
effect on AUROC.

## Why I expect it to work
Almost every human acceptor has a canonical YAG with a pyrimidine tract upstream. A random genomic window has an AG
at a given position on either strand only about 1/8 of the time, and only a fraction of those also have a
pyrimidine-rich stretch just upstream. Positive windows put the boundary at an exact position. Once that position is
fixed, nearly all random negatives can be rejected using the AG alone, and the PWM and other features rank what is
left.

## Dev results (9 of 10 evaluations used)
| # | change | AUROC |
|---|---|---|
| 1 | core PWM, max-pooled over boundary 292–309, threshold 2 | 0.8974 |
| 2 | search window narrowed to 299–302 | 0.9572 |
| 3 | narrowed to 299–300 | 0.9691 |
| 4 | 300 only on both strands → sensitivity fell to 0.50, so one strand is offset by 1 | 0.7453 |
| 5 | exact geometry (forward boundary 300, reverse-complement 299) + ungated AG penalty + gated exon filter | 0.9730 |
| 6 | threshold 0 + upstream T-richness | 0.9797 |
| 7 | + further-upstream intron / further-downstream exon composition (no change → removed) | 0.9796 |
| 8 | AG-exclusion penalty gated by strand | 0.9803 |
| 9 | + downstream donor feature (**final**) | **0.9819** |

At the final model's score > 0 cutoff, dev accuracy is 0.947, sensitivity 0.918, specificity 0.975, and 47.2% of
windows are predicted positive.

Caveat: the boundary position (evals 2–4) and the decision to keep or drop features were chosen from aggregate dev
scores, so the final model is lightly tuned to dev. The weights themselves were never fitted. The geometry comes from
how the dataset is built, so I expect it to carry over to the chr20/21 test set.

Helper files I left in the folder: `mytest.py` and `mytest2.py` are sanity checks on synthetic sequences, and
`weights_v8.py` is a backup of the eval-8 model.
