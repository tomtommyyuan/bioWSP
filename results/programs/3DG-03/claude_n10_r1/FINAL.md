# Final model: hand-set promoter–enhancer contact scorer (monocyte PCHi-C, CHiCAGO ≥ 5)

## What the model does
`score = W0·x + b + W2·relu(W1·x + b1)`. All weights go into the `detected` logit and the `not_detected` logit stays 0.
There is one hidden unit, and every number was set by hand.

| input | weight | reason |
|---|---|---|
| log10_distance | −1.3 (linear) | Contact frequency falls roughly as a power law of distance, and CHiCAGO's power falls with it. This is the main signal. |
| hidden: relu(−log10_distance − 2) | output −2.0 | Below ~45 kb (scaled −2), CHiCAGO's distance background ("Brownian" component) is very high, so close pairs rarely reach a score of 5. The score therefore peaks near ~45 kb and falls on both sides. |
| other_end_h3k27ac_signal | +0.35 | Strongly acetylated (active) enhancers are the ones most often found looped to promoters. |
| other_end_h3k4me1_signal | +0.15 | Enhancer priming mark; weaker evidence. |
| other_end enhancer / H3K4me1 / H3K27ac fraction | +0.15 each | Broad, fully marked elements (super-enhancer-like). |
| bait_h3k27ac_present / signal | +0.4 / +0.15 | Active promoters act as interaction hubs with more detected contacts. |
| bait_h3k4me1_present / signal | +0.2 / +0.05 | Marks an active or poised regulatory neighbourhood. |
| bait fractions | 0 | No clear prior on these. |
| bias | −3.5 | Only affects the score > 0 threshold. It does not change the ranking. |

## Why I expect it to work
Within 20 kb–1 Mb, distance is the strongest single predictor of whether a capture Hi-C contact is called. The dev
runs showed the relationship is not monotonic: detection is weaker at the very shortest distances. On top of
distance, the activity of both ends (H3K27ac at the enhancer and the promoter) adds a smaller but consistent boost.

## Dev results (all 8 of the 10 `eval_dev.py` runs I used; dev detected rate 4.28%)
| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | first prior: linear distance plus extra short-range *bonus* below ~110 kb | 0.0922 | 0.7389 |
| 2 | enhancer fractions −0.15 (a guess that they stand in for fragment length) | 0.0880 | 0.7293 |
| 3 | enhancer fractions +0.15 instead | 0.0946 | 0.7337 |
| 4 | short-range bonus removed | 0.1002 | 0.7358 |
| 5 | short-range *penalty* below ~45 kb (−1.0) | 0.1090 | 0.7380 |
| 6 | penalty −2.0 (**final model**) | **0.1163** | 0.7406 |
| 7 | penalty threshold moved to ~70 kb | 0.1150 | 0.7426 |
| 8 | larger enhancer H3K27ac signal / bait H3K27ac weights | 0.1158 | 0.7428 |

For the final model (run 6), counting score > 0 as detected gives sensitivity 0.057, specificity 0.988 and 1.35%
predicted detected. AUPRC is about 2.7× the 4.28% base rate.

The final `weights.py` has the same numbers as run 6; only the comments changed. Runs 6–8 differ by less than
0.002 AUPRC, which is probably noise, so I stopped tuning to avoid overfitting the 4 dev chromosomes. Two dev
evaluations were left unused.

Caveat: the shape of the distance curve (sign of the short-range term and the ~45 kb threshold) was chosen with
help from these dev scores, not from prior knowledge alone.
