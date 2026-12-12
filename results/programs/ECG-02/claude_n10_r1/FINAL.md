# Final model: hand-set evidence-sum AF detector

## What it does
`weights.py` builds a one-hidden-layer model (H = 26) in which every pair of ReLU units forms a clipped ramp
`clip((v·x − lo)/(hi − lo), 0, 1)`. The AF score is a weighted sum of 13 such ramps plus a bias of −4.5, which
works like adding up log-odds evidence in naive Bayes. Only the AF logit is used (`W0` = 0, other-rhythm logit = 0).
No number was fitted to data. All the ramp ranges and weights come from physiology and from the feature
percentiles given in TASK.md.

Evidence for AF (weight):
- **RR spread that resists ectopic beats**: `rr_mad_ms − 0.04·rr_median_ms`, ramp −5 → 25 ms (2.5). The MAD is
  roughly 2–4% of the RR in sinus rhythm and above 8–10% in AF. Isolated ectopic beats barely change it.
- **Spread of RR values**: `rr_entropy_bits`, 1.6 → 2.8 bits (2.0). In AF the RR intervals fall into many 50-ms bins.
- **No P wave**: `p_corr_mean`, ramp from 0.75 down to 0.30 (2.5). Before conducted beats a P wave repeats from
  beat to beat. Fibrillatory waves do not.
- **Beat-to-beat irregularity**: `rmssd_norm` 0.07 → 0.22 (1.0), `pnn20` 0.5 → 0.85 (1.0), `pnn50` 0.25 → 0.65 (0.6).
  These are kept moderate because ectopic beats and sinus arrhythmia also raise them.
- **Random sequence**: `rr_tpr` 0.50 → 0.64 (0.8). A random sequence has a turning-point ratio of about 2/3.
- **Small averaged P region**: `p_avg_ptp_mv` from 0.10 down to 0.03 mV (0.4). This is weak because the
  recordings are uncalibrated.

Evidence against AF (non-AF patterns and noise guards):
- Alternating rhythm such as bigeminy: `rr_tpr` 0.78 → 0.90 (−1.0).
- Implausibly variable RR, which points to noise or missed or extra beats: `rr_cv` 0.40 → 0.60 (−3.0) and
  `rmssd_norm` 0.55 → 0.80 (−1.0).
- Too few beats (< 30 → 18) (−1.0) or too many beats (85 → 110) (−0.5), which suggests a detection failure.

Atrial flutter and junctional rhythm are mostly regular, so the irregularity terms already keep their scores low.

## Why I expect it to work
AF is defined by an irregularly irregular ventricular response together with the absence of organised atrial
activity. The model's strongest weights go to the measures of these two things that hold up best: the median-based
RR spread, the RR entropy and the P-wave correlation. Measures that ectopy or sinus arrhythmia can inflate get less
weight. I checked the scores by hand on made-up profiles (`probe.py`: sinus, sinus with PVCs, bigeminy, AF, fast
AF, 2:1 flutter, noise), and they ranked in the expected order.

## Dev results (3 records, 7% AF)
| version | change | AUPRC | AUROC | sens | spec | pred. AF |
|---|---|---|---|---|---|---|
| 1 | initial weights | 0.8382 | 0.9843 | 0.967 | 0.932 | 13.5% |
| 2 | MAD 2.0→2.5, rmssd_norm 1.5→1.0, stronger noise guards | 0.8545 | 0.9859 | 0.963 | 0.939 | 12.8% |
| 3 | P-wave correlation 1.5→2.5 | 0.8644 | 0.9871 | 0.974 | 0.935 | 13.3% |
| 4 (final) | entropy 1.5→2.0, pnn50 1.0→0.6 | 0.8640 | 0.9871 | 0.974 | 0.933 | 13.4% |

I used 4 of the 10 dev evaluations. Each change was a principled re-weighting, not a search. I kept version 4
even though it is level with version 3, because it leans more on measures that ectopic beats do not distort. I
stopped there so as not to overfit three dev records. The threshold of 0 flags more windows than the dev
prevalence. That does not affect AUPRC, which depends only on the ranking.
