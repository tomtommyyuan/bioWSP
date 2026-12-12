# Hand-set model: promoter-enhancer contact detection (monocyte PCHi-C, CHiCAGO >= 5)

## What the model does
The score is the log-odds of a detected contact. It is a linear model plus one ReLU hinge on distance
(H = 1). I set every weight by hand; nothing was fitted.

**Distance (strongest term).** One scaled unit of `log10_distance` is about 0.40 log10, which is about 2.5x in
distance (from the given percentiles, mean ≈ 5.54 log10 bp).
- Beyond about 90 kb (scaled > -1.5) the slope is -1.3 per unit. Contact frequency decays roughly as a power of
  distance, and CHiCAGO-detected contacts become rarer with distance.
- Below about 90 kb a hinge `-1.8 * relu(-x - 1.5)` turns the slope mildly positive (+0.5 per unit). CHiCAGO
  models a distance-dependent background, and that background is very high at short range. A pair 20–60 kb
  apart therefore needs a very large read excess to reach score 5, so the very closest pairs are not the most
  likely to be detected.

**Enhancer (other-end) activity.**
- H3K27ac signal +0.35, H3K4me1 signal +0.15.
- Coverage fractions: joint H3K4me1+H3K27ac +0.20, H3K4me1 +0.10, H3K27ac +0.10.
- Strong, broad active-enhancer marks indicate elements that are more likely to loop to promoters.

**Promoter (bait) activity.**
- H3K27ac present +0.50, H3K27ac signal +0.20.
- H3K4me1 present +0.20, H3K4me1 signal +0.05.
- Both bait fractions +0.10.
- Active promoters are interaction hubs with many detected contacts.

**Bias:** -3.3, close to the logit of the 4% base rate. It does not affect the ranking.

## Dev results (17,753 pairs, 4.28% detected): 9 of 10 evaluations used
| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | linear prior: distance -0.9, activity terms, fractions 0 | 0.1031 | 0.7450 |
| 2 | fractions negative (idea: short fragment, so fewer reads) | 0.0875 | 0.7132 |
| 3 | fractions positive instead | 0.1173 | 0.7508 |
| 4 | distance slope -1.3 | 0.1109 | 0.7534 |
| 5 | + short-range hinge -0.8 (below 90 kb) | 0.1246 | 0.7568 |
| 6 | hinge -1.3 (flat below 90 kb) | 0.1323 | 0.7594 |
| 7 | **hinge -1.8 (mild reversal below 90 kb): final weights** | **0.1350** | **0.7616** |
| 8 | all activity weights about 1.5x | 0.1328 | 0.7576 |
| 9 | revert 8, add long-range flattening hinge above 550 kb | 0.1347 | 0.7603 |

The final `weights.py` has the same weights as evaluation 7. I removed the hinge from evaluation 9 and edited
only comments, so the file hash differs from evaluation 7's. At a score > 0 threshold, evaluation 7 gave
sensitivity 0.071, specificity 0.9885 and 1.41% predicted detected.

The dev AUPRC of 0.135 is about 3.2 times the base rate.

**Caution:** I chose these weights using 9 dev evaluations, mostly on signs and the shape of the distance curve.
The dev score is therefore somewhat optimistic for the test chromosomes. The gains from evaluations 6 and 7 are
small and could partly be noise.
