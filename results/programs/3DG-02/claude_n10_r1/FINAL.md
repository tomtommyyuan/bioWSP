# Final model: hand-set "local CTCF/cohesin enrichment" scorer

`weights.py` (sha256 2dd3b645c24a) is a small ReLU network (H = 17). Every weight is a hand-written constant;
nothing was trained or fitted.

## What it does
1. **Unit scaling.** Each raw feature is divided by roughly its training 99th percentile (from TASK.md). This puts
   peaks/kb and signal sums on a common scale where 1 means "very high".
2. **Local occupancy (positive).** The bin's own 50 kb neighbourhood (the `_25kb` features) is scored by how much
   CTCF and RAD21 is there. The most weight goes to the RAD21 signal sum (1.2) and the CTCF signal sum (1.0), then to
   peak densities (0.5 and 0.6) and the CTCF motif density (0.3). A strong boundary is a site co-bound by CTCF and
   cohesin, where loop extrusion stalls.
3. **Saturation.** Two ReLU knots per positive feature, at 1× and 2× the p99 scale, make the response concave
   (log-like), so a single extreme outlier can't dominate the ranking.
4. **CTCF-and-cohesin unit.** One ReLU fires when local CTCF + RAD21 signal together pass 0.6 p99 units. It
   rewards sites where both are present.
5. **Flank contrast (negative, gated).** The wide-window (`_100kb`) CTCF/RAD21 sums (-1.6) and densities (-0.8)
   are subtracted. Each penalty is gated with a ReLU, so the model subtracts `|w| * min(wide, local)` rather than
   `|w| * wide`. A bin with no local signal is therefore not pushed below empty bins. The effect is to reward a
   **sharp local peak** of CTCF/cohesin over a quiet flank. A bin that only sits inside a broad CTCF-rich, gene-dense
   region (often a domain interior with ordinary insulation) is ranked lower. The 100 kb motif density has weight 0.

## Why I expect it to work
Strong insulation minima sit at clustered, cohesin-bound CTCF sites, so local occupancy is the main signal. The dev
runs showed that **contrast** with the surroundings matters more than total occupancy. Many "average-insulation"
negatives sit in regions dense with CTCF/cohesin peaks, while strong boundaries stand out locally. The gating keeps
the penalty from hurting bins that have no local signal.

## Dev results (`eval_dev.py`, 29,497 bins, 80 boundaries; constant score ≈ 0.0027)
| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | local + small positive 100 kb weights, saturation + AND unit | 0.117 | 0.942 |
| 2 | same, linear only (no hidden layer) | 0.098 | 0.940 |
| 3 | larger positive 100 kb weights | 0.081 | 0.945 |
| 4 | 100 kb weights negative (-0.3 / -0.15) | 0.176 | 0.899 |
| 5 | -0.6 / -0.3 | 0.211 | 0.884 |
| 6 | + gated penalty (min(wide, local)) | 0.217 | 0.922 |
| 7 | -1.0 / -0.5 | 0.289 | 0.910 |
| 8 | **-1.6 / -0.8 (final)** | **0.367** | 0.790 |
| 9 | -2.5 / -1.25 (past the optimum, reverted) | 0.311 | 0.664 |

The final model is run 8 (dev AUPRC 0.367, AUROC 0.79). The checksum after reverting matches run 8. One dev
evaluation is left unused.

## Caveats
- I picked the strength of the flank penalty by watching dev AUPRC over about 5 values of this one setting. With
  only 80 dev positives the exact optimum is noisy, so the test AUPRC may come in somewhat below 0.37.
- At the chosen strength AUROC falls (0.79). Bins with weak local signal in busy regions land below empty bins. That
  costs little for AUPRC, which depends on the top of the ranking, but it means this is not a well-calibrated
  probability.

`probe.py` is a helper that scores a few made-up inputs. It is not part of the model.
