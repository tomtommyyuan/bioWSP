# Final model: hand-set clipped-evidence score for atrial fibrillation

## What it does
The score is a sum of bounded "evidence" terms. Each term is a clipped ramp,
`weight * clip((x - lo) / (hi - lo), 0, 1)`, where `lo` is a value typical of non-AF rhythm and `hi` a value
typical of AF (for features that fall in AF, hi < lo). Each ramp takes two ReLU units
(`relu(s(x-lo)) - relu(s(x-hi))`), so the model uses the hidden layer (H = 22) and W0 = 0. All the weight is in
the AF logit; the other_rhythm logit is 0.

| feature | non-AF anchor | AF anchor | weight | reason |
|---|---|---|---|---|
| rmssd_norm | 0.05 | 0.22 | 1.0 | beat-to-beat irregularity, scaled for heart rate |
| rr_cv | 0.05 | 0.17 | 1.0 | overall RR spread |
| rr_mad_ms | 15 | 70 | 2.0 | robust spread: a few ectopic beats hardly move it, but AF raises it |
| pnn50 | 0.10 | 0.60 | 0.75 | many large successive differences |
| pnn20 | 0.35 | 0.85 | 0.5 | " |
| rr_entropy_bits | 1.2 | 2.7 | 1.5 | RR intervals spread over many 50 ms bins |
| rr_tpr | 0.45 | 0.64 | 0.75 | AF RR series behaves almost randomly (TPR ≈ 2/3); sinus variability is smoother |
| p_corr_mean | 0.70 | 0.25 | 1.75 | no repeatable P wave before the beats in AF |
| p_avg_ptp_mv | 0.10 | 0.035 | 0.5 | flat beat-averaged pre-beat segment in AF |
| rr_median_ms | 850 | 620 | 0.5 | AF in this database usually conducts fast |

Two one-sided penalties: TPR > 0.80 (alternating RR intervals from bigeminy or trigeminy) and median RR < 330 ms
(implausibly fast, most likely noise detections). The bias is minus half the total weight, so a score > 0 means
more than half of the maximum evidence.

## Why I expect it to work
AF has two signs: an irregularly irregular ventricular response and no organised atrial activity. The model
rewards both, using several features that overlap, so no single measurement drives the score. Clipping limits how
much any one feature can add, so extreme values from noise or detection errors can't take over the ranking.
Robust dispersion (MAD, entropy) gets more weight than rmssd and pNN, which a single ectopic beat inflates. Regular
rhythms, including atrial flutter with fixed block and junctional rhythm, get low scores. On hand-made prototype
inputs (`probe.py`) the scores were: sinus −4.9, sinus with PVCs −1.6, flutter 2:1 −3.7, bigeminy +1.4 (the main
expected confusion) and AF +5.1.

## Dev results (3 records, 7% AF)
- Version 1 (rmssd 1.5, MAD 1.5, pnn50 1.0, entropy 1.0; snapshot in `weights_v1.py`): AUPRC 0.8193,
  AUROC 0.9832, sensitivity 0.974, specificity 0.915, 15.1% predicted AF.
- **Final** (more weight on robust spread): AUPRC 0.8167, AUROC 0.9831, sensitivity 0.974, specificity 0.923,
  14.3% predicted AF.

The two versions are within dev noise of each other. I kept the final one because its reasoning about ectopic
beats is sounder and its specificity is a little higher, and I did not tune further against only three records.
I used 2 of the 10 dev evaluations.
