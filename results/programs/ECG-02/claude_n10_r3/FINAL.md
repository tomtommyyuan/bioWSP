# Hand-written atrial fibrillation detector

## What the model does
`weights.py` builds a one-hidden-layer model (H = 28) with no training: every number is a hand-set constant.
Each hidden-unit pair makes a saturating "ramp", `ramp(f; lo, hi) = (relu(f-lo) - relu(f-hi)) / (hi-lo)`, which
goes from 0 below `lo` to 1 above `hi`. The AF score is a weighted sum of 14 ramps plus a bias. All of it goes into
`logits[1]`; `logits[0] = 0`, and `W0` is zero.

Evidence for AF (weight):
- **Irregular RR intervals** ("irregularly irregular"): rmssd_norm 0.05→0.16 (+1.5), rr_cv 0.05→0.14 (+0.5),
  pnn50 0.15→0.55 (+1.0), pnn20 0.40→0.80 (+0.5), RR entropy 1.5→2.7 bits (+1.0).
- **Robust spread**: rr_mad_ms 15→60 ms (+2.0). This is the weight I trust most. A few ectopic beats in sinus
  rhythm push up RMSSD and pNN50 but barely move the MAD; in AF, the whole RR distribution is wide.
- **No organised P wave**: p_corr_mean 0.35→0.75 (−2.0) and p_avg_ptp_mv 0.04→0.12 mV (−0.5). Consistent, sizeable
  pre-beat waves point to sinus rhythm.
- **Rate**: rr_median 600→950 ms (−0.5). AF tends to be faster.
- **Turning-point ratio**: an AF RR series is close to random (TPR ≈ 2/3). TPR 0.40→0.55 adds +0.7, so smooth,
  respiratory-like variation (low TPR) counts against AF. TPR 0.80→0.92 subtracts 1.0, so bigeminy-like
  alternation counts against AF.
- **Implausible values** (noise or detector failure, not AF): rmssd_norm 0.55→0.90 (−1.0), n_beats 95→130 (−1.0),
  and fewer than 10–20 beats (−1).

Bias = −5. With these weights, a typical sinus window scores about −6, sinus with frequent ectopy about −3.5, and
a typical AF window about +3.

## Why I expect it to work
AF is defined by missing atrial organisation, which shows up as an irregularly irregular ventricular response and
no P waves. The features measure exactly these two things. The weights favour robust or saturating measures
(MAD, ramps) so that single ectopic beats and extreme noise values cannot dominate. The score depends only on
physiology, not on any record, so it should transfer to unseen records. Atrial flutter with variable conduction
and noisy segments are the expected sources of false positives.

## Dev results (python3 eval_dev.py; 4 of 10 runs used)
| version | AUPRC | AUROC | sens | spec | pred. AF |
|---|---|---|---|---|---|
| **1 (final)** | **0.8867** | **0.9885** | 0.945 | 0.947 | 11.9% |
| 2: more MAD/P weight, less RMSSD | 0.8860 | 0.9885 | 0.923 | 0.952 | 11.3% |
| 3: v2 + AND unit (irregular AND no P wave) | 0.8706 | 0.9865 | 0.904 | 0.952 | 11.1% |
| 4: v1 with less P weight (−1.5) | 0.8837 | 0.9879 | 0.949 | 0.943 | 12.3% |

The versions differ by about as much as noise across only 3 dev records. I kept version 1, my initial
knowledge-based design, instead of tuning further to the dev set.
