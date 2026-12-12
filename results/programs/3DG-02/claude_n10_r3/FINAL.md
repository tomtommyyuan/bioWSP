# Final model: hand-set "isolated strong CTCF+cohesin site" scorer

## What it does
`weights.py` builds a model with one hidden ReLU unit. No training was done.

1. **Units.** Each raw input is divided by about its training 99th percentile (from TASK.md: 0.10/kb for 25 kb
   densities, 672 for the 25 kb CTCF signal sum, 340 for the 25 kb RAD21 signal sum, and so on). After that,
   the weights are on a "fraction of a high value" scale.
2. **Local occupancy (positive).** CTCF peak density +1.0, CTCF signal +1.0, RAD21 density +1.0 and RAD21
   signal +1.5 in the 25 kb window. Cohesin gets a little more weight because CTCF sites that hold cohesin are
   the loop anchors that do the insulating. CTCF motif density gets small positive weights (+0.2 at 25 kb, +0.1
   at 100 kb).
3. **Co-occupancy bonus (hidden unit).** `relu(ctcf_sig25/672 + rad21_sig25/340 - 1)` with output weight +2.
   This adds score only when the bin has strong CTCF signal *and* strong cohesin signal, which pushes strong,
   cohesin-bound anchors to the top of the ranking.
4. **Regional contrast (negative).** All four 100 kb CTCF/RAD21 inputs get weight -2.5. The 25 kb window lies
   inside the 100 kb window, so this rewards a strong site that stands out from its surroundings and penalises
   bins inside large, evenly spread clusters of CTCF/cohesin peaks. Those clusters are typical of gene-dense
   domain interiors, where many small loops share out the insulation and no single bin is a deep minimum.

Score = logit[strong_boundary] − logit[not_a_boundary] = the sum above. Biases are 0, because only the
ranking matters.

## Why I expect it to work
Strong insulation minima tend to sit on prominent convergent CTCF sites bound by cohesin. A single dominant
anchor makes a sharp, deep drop in the insulation score. Bins inside dense CTCF/cohesin neighbourhoods tend
to show gradual or shared insulation instead. The dev results backed both ideas: the co-occupancy unit and
the local-versus-regional contrast each improved AUPRC.

## Dev results (`eval_dev.py`, 9 of 10 runs used; positive rate ≈ 0.0027)
| step | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | linear, all positive weights (100 kb at +0.4–0.5) | 0.083 | 0.938 |
| 2 | + co-occupancy hidden unit | 0.115 | 0.941 |
| 3 | + higher-threshold co-occupancy unit + peak-cluster unit | 0.110 | 0.938 (reverted) |
| 4 | 100 kb weights set to 0 | 0.142 | 0.930 |
| 5 | 100 kb weights −0.3 | 0.166 | 0.897 |
| 6 | 100 kb weights −0.6 | 0.191 | 0.884 |
| 7 | 100 kb weights −1.0 | 0.222 | 0.835 |
| 8 | 100 kb weights −1.5 | 0.269 | 0.776 |
| 9 | **100 kb weights −2.5 (final)** | **0.305** | 0.687 |

## Caveats
- The regional weight was picked by stepping one hand-chosen number against the dev set, which has only 80
  positives. The dev score is therefore somewhat optimistic for the test set. AUPRC was still rising at −2.5;
  I stopped there instead of chasing the dev set further.
- The low AUROC is a deliberate trade. Bins with little local signal but a busy neighbourhood are pushed far
  down, which hurts the middle and bottom of the ranking but sharpens the top, and the top is what AUPRC
  rewards when positives are this rare. If you care more about AUROC, the step-2/step-4 settings rank the
  full set better.
