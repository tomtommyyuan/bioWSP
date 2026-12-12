# Hand-written AF detector

`weights.py` builds a one-hidden-layer model (H = 20) with no training. The weights are set by hand. The hidden units
come in pairs, and each pair makes one clipped ramp `clip((a·x − lo)/(hi − lo), 0, 1)` from
`relu(a·x − lo) − relu(a·x − hi)`. The AF score is a weighted sum of 10 such ramps plus a bias of −3. `W0` is zero.
Because each ramp is capped, no single feature can take over the score. This matters for noisy windows where the RR
values are extreme.

| evidence | ramp (lo → hi) | weight | reason |
|---|---|---|---|
| rmssd_norm | 0.05 → 0.20 | +2 | AF is irregular from beat to beat; sinus rhythm stays below about 0.05 |
| rr_mad_ms − 0.03·rr_median_ms | 0 → 50 ms | +2 | Robust spread of RR scaled to rate. Isolated ectopic beats raise rmssd and SD but not the MAD, so this keeps sinus rhythm with PVCs/PACs low |
| pnn50 | 0.25 → 0.70 | +1 | In AF, most successive RR differences are large |
| rr_entropy_bits | 1.5 → 3.0 | +1 | AF spreads RR intervals over many bins |
| rr_tpr | 0.35 → 0.52 | +0.7 | An uncorrelated RR sequence (AF) has a turning-point ratio of about 2/3; smooth sinus arrhythmia gives lower values |
| rr_tpr | 0.76 → 0.90 | −2 | Bigeminy or strict alternation gives values near 1, which is not AF |
| p_corr_mean | 0.25 → 0.75 | −2 | Matching P waves before each beat mean organised atrial activity |
| p_avg_ptp_mv | 0.03 → 0.10 | −0.5 | A clear averaged P wave (f-waves average out). The signal is uncalibrated, so the weight is low |
| −rr_median_ms | 900 → 600 ms | +0.5 | AF here tends to have a faster ventricular rate |
| rr_cv | 0.45 → 0.70 | −1 | Extreme variability usually comes from detection errors or noise, not AF |

## Why I expect it to work
The model uses the two standard signs of AF:
- **RR intervals that are irregular with no pattern.** Several measures that overlap (normalised RMSSD, MAD, pNN50,
  entropy) are averaged so that no single one carries the score.
- **No consistent P wave.**

The other terms target the usual false positives:
- **Ectopic beats:** the MAD term keeps them low.
- **Bigeminy:** the high turning-point-ratio term counts against it.
- **Atrial flutter with fixed block:** its RR intervals are regular, so it scores low.

I checked hand-built example windows only (`try_cases.py`), not real data. Sinus rhythm scored −4.3, sinus with PVCs
−1.9, bigeminy −0.4 and 2:1 flutter −4.4. Fast AF scored +4.1 and slow AF +3.4.

## Known weaknesses
- **Noisy windows:** detection errors can look like AF. The cv term only partly offsets this; the noisy example
  still scored +3.2.
- **Flutter with variable block:** it is irregular, so it may score as AF.
- **Threshold:** the bias of −3 is a guess. AUPRC depends only on the ranking, so this mainly affects the reported
  accuracy and sensitivity, not the goal metric.
