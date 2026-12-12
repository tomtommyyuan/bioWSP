The final model is in `weights.py`. It is a deterministic, hand-written
piecewise-linear AF score with 30 ReLU units. Every coefficient is an explicit
constant or follows from the feature/class names. The build function uses only
NumPy and does not read files, access the network, or start processes. No training,
regression, optimization, or data inspection was performed. Ten manually specified
candidates were compared using the permitted aggregate dev evaluations.

The other-rhythm logit is zero; the AF logit is the score. The direct linear matrix
is zero. Each pair of hidden units implements a bounded ramp:
`effect * (relu(z) - relu(z - width)) / width`. The AF bias is -3.8.

The model combines these physiological rules:

- Sustained RR irregularity raises the score. Bounded positive evidence comes
  from CV (0.03 to 0.20; maximum 1.7), robust MAD (10 to 80 ms; 1.8), normalized
  RMSSD (0.045 to 0.26; 1.0), pNN50 (0.08 to 0.72; 2.0), RR entropy (1 to 3 bits;
  1.1), and pNN20 (0.35 to 0.90; 0.5). Saturation limits the influence of extreme
  measurements, while MAD and the difference shares favor irregularity affecting
  many beats over an isolated abnormal interval.
- A consistent pre-beat waveform is evidence for organized atrial activity.
  Correlation from -0.05 to 0.80 contributes a penalty up to 8.0. Averaged
  pre-beat amplitude from 0.015 to 0.12 mV contributes a smaller penalty up to
  1.0, because amplitude depends on the recording channel and assumed calibration.
  These are waveform proxies, not explicit P-wave detections.
- Independent, continuously distributed RR intervals have an expected turning-point
  ratio near 2/3. Ratios below 0.60 incur a penalty reaching 2.0 at 0.30; ratios
  above 0.76 incur a penalty reaching 1.7 at 0.96. This discounts smooth sinus
  modulation and strongly alternating patterns.
- SD large relative to MAD suggests outliers, ectopy, or missed detections:
  `0.5 * rr_sd_ms - rr_mad_ms - 8`, clipped over 50 ms, contributes a penalty up
  to 1.6. Wide variation with low entropy suggests a few preferred cycle lengths:
  `0.006 * rr_sd_ms - rr_entropy_bits + 1.7`, clipped over 1.3, contributes a
  penalty up to 2.2. This can help discount patterned ectopy and flutter with
  discrete AV conduction ratios.
- RMSSD/SD is approximately sqrt(2) for independent intervals, closer to 2 for
  alternating intervals, and smaller for smooth modulation. Excess
  `rmssd_norm - 1.65 * rr_cv - 0.015`, clipped over 0.08, contributes a penalty
  up to 1.8. Excess `0.95 * rr_cv - rmssd_norm - 0.015`, clipped over 0.08,
  contributes a penalty up to 1.0.
- Sparse beat detections reduce confidence in the rhythm measurements. A penalty
  increases below 12 beats and reaches 3.0 at 3 or fewer beats, including the
  windows whose rhythm measurements have been replaced by medians.

These rules aim to rank irregular rhythms with weak atrial organization above
organized rhythms and common causes of non-AF irregularity. Mean RR, median RR,
and absolute RMSSD receive no direct weight; the provided normalized measurements
already represent the relevant rate-adjusted variability.

All observed dev results are below. Sensitivity, specificity, and predicted AF
share use `score > 0`. Each change is relative to the preceding candidate except
where a restoration is stated.

| Call | Hand-written candidate | AUPRC | AUROC | Sensitivity | Specificity | Predicted AF |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial RR and waveform rules; correlation penalty 1.5 | 0.7881 | 0.9813 | 0.901 | 0.957 | 10.7% |
| 2 | Correlation penalty 3.0 | 0.8210 | 0.9842 | 0.868 | 0.961 | 10.1% |
| 3 | Correlation penalty 4.5 | 0.8411 | 0.9860 | 0.798 | 0.969 | 8.7% |
| 4 | Correlation ramp -0.05 to 0.80; amplitude ramp 0.015 to 0.12 mV with penalty 1.0 | 0.8437 | 0.9855 | 0.702 | 0.980 | 7.0% |
| 5 | Add low-entropy/wide-spread penalty | 0.8600 | 0.9876 | 0.702 | 0.983 | 6.7% |
| 6 | Correlation penalty 6.0 | 0.8720 | 0.9886 | 0.640 | 0.990 | 5.6% |
| 7 | Low turning-point penalty starts at 0.60 and reaches 2.0 at 0.30 | 0.8722 | 0.9886 | 0.625 | 0.991 | 5.4% |
| 8 | Replace absolute MAD ramp with softened 4% and 8% mean-RR thresholds | 0.8658 | 0.9882 | 0.610 | 0.991 | 5.3% |
| 9 | Restore absolute MAD; correlation penalty 8.0; final selection | **0.8819** | **0.9894** | **0.511** | **0.996** | **4.1%** |
| 10 | Remove amplitude evidence | 0.8694 | 0.9887 | 0.614 | 0.991 | 5.4% |

The final file restores candidate 9 exactly (reported SHA-256 prefix
`765ba820bd81`). Its dev evaluation used 3,681 windows. The evaluator did not print
accuracy, so no accuracy value is inferred. All ten allowed scoring calls were
used; none failed. The fixed bias was kept throughout because the objective is
ranking, not optimizing the score-zero operating point.

Validation passed on the restored final model: `python3 check.py` reported
`CHECK OK`, 30 hidden units, and SHA-256 prefix `765ba820bd81`. The
hand-constructed examples in `synthetic_check.py`, run with
`python3 run.py synthetic_check.py`, check that moderate and marked AF examples
outrank regular sinus rhythm, respiratory sinus modulation, isolated ectopy,
bigeminy, regular flutter, and a missing-beat example. They also check deterministic
weights and invariance to feature-list order. All synthetic checks passed;
the AF examples scored 0.3778 and 2.6048, above every comparison example.
Synthetic examples were not used to fit parameters.

The dev set contains only three records with about 7% AF, so its results do not
establish performance on the hidden records. Channel morphology, detector errors,
mixed-rhythm windows, and irregular flutter can still confound these aggregate
measurements. No hidden-test result is available.
