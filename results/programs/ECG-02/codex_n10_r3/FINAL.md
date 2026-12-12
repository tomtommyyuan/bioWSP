# Hand-written AF rhythm detector

The final model is `weights.py`, with deterministic `build(features, classes)`
returning NumPy arrays for the specified architecture. It uses 28 ReLU units,
a zero direct linear branch, and a zero `other_rhythm` logit. The
`atrial_fibrillation` logit is therefore the ranking score. Feature and class
positions are resolved by name. Every coefficient is a hand-written constant;
there is no training, optimization, regression, randomization, or file/network/
process access in `build()`.

## Physiological rules

- Reward sustained RR irregularity using coefficient of variation, normalized
  RMSSD, pNN20, pNN50, entropy, and robust median absolute deviation. The MAD
  contribution is centered on 7% of mean RR with a 50 ms transition band, so
  the same absolute deviation means more at a faster heart rate. Evidence
  saturates: arbitrarily large variability cannot by itself force a high score.
- Favor irregular temporal ordering near the independent-interval turning-point
  ratio of two thirds. Penalize unusually frequent turning points and RMSSD
  exceeding 1.65 times SD plus 10 ms, both characteristic of short/long
  alternation. Penalize RMSSD below 1.05 times SD, suggesting smooth modulation.
- Penalize SD that is large relative to MAD: the hinge activates when
  `0.55 * rr_sd_ms - rr_mad_ms > 10`. This reduces confidence when a few
  outliers dominate the variability. A separate penalty activates when
  `rr_entropy_bits < 1.3 + 0.006 * rr_sd_ms`, suggesting a concentrated or
  discrete distribution despite substantial dispersion, as can occur with
  ectopy or variable-block flutter.
- Reduce AF evidence for a reproducible pre-beat waveform. Correlation has a
  larger bounded penalty than amplitude, since amplitude is uncalibrated and
  the fixed pre-beat window can contain other ECG components.
- Penalize extreme RR coefficient of variation and very small beat counts.
  This keeps median-imputed RR measurements from being treated as affirmative
  evidence in windows with fewer than five beats. The redundant RR median is
  unused.

These rules reflect AF's combination of persistent, broadly distributed,
irregular beat timing and reduced organized atrial activity. The score is an
evidence ranking, not a calibrated probability. The zero threshold was set by
hand rather than optimized.

## Development evaluations

All ten permitted evaluations were used. Each evaluated a manually specified
physiological rule change; no per-window data or labels were accessed. The
evaluator reported the following on 3,681 windows:

| Call | Candidate change | AUPRC | AUROC | Sensitivity | Specificity | Predicted AF |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial bounded physiological score | 0.7546 | 0.9783 | 0.949 | 0.939 | 12.6% |
| 2 | Add RMSSD/SD alternation penalty | 0.7691 | 0.9803 | 0.949 | 0.943 | 12.3% |
| 3 | Make robust MAD evidence relative to mean RR | 0.7760 | 0.9812 | 0.952 | 0.947 | 11.9% |
| 4 | Strengthen pre-beat correlation penalty | 0.8001 | 0.9834 | 0.934 | 0.953 | 11.3% |
| 5 | Replace amplitude penalty with amplitude-limited extra correlation evidence | 0.7897 | 0.9834 | 0.945 | 0.953 | 11.3% |
| 6 | Return to call 4 and add low-entropy/high-SD penalty | 0.8084 | 0.9846 | 0.934 | 0.958 | 10.8% |
| 7 | Add modest rewards beyond CV and entropy saturation thresholds | 0.7130 | 0.9810 | 0.934 | 0.955 | 11.1% |
| **8** | **Return to call 6 and strengthen SD-versus-MAD outlier penalty** | **0.8116** | **0.9853** | **0.934** | **0.961** | **10.5%** |
| 9 | Add a penalty for turning-point ratios below 0.55 | 0.8112 | 0.9853 | 0.934 | 0.961 | 10.5% |
| 10 | Return to call 8 and adjust excess-turning threshold for beat count | 0.8114 | 0.9853 | 0.934 | 0.961 | 10.5% |

The final file restores call 8, whose evaluator SHA-256 prefix was
`27ace055b5eb`. Accuracy was not printed by the evaluator, so it is not
invented here. Sensitivity, specificity, and predicted AF use `score > 0`.

The dev set contains only three records and approximately 7% AF. These aggregate
results guided selection among hand-written alternatives; they do not establish
hidden-test performance, and the small differences among the last candidates
should not be treated as strong evidence of generalization. Ambiguous flutter,
transition windows, and detection artifacts remain limitations.

## Validation

- `python3 check.py` verifies sandbox construction, shapes, finite values, and
  synthetic execution of the final 28-unit model.
- `python3 run.py physiology_checks.py` checks deterministic construction and
  invariance to feature/class ordering. On constructed examples, typical, fast,
  slow, and modest-variability AF rank above regular sinus rhythm, fixed-block
  flutter, smooth sinus arrhythmia, isolated ectopy, bigeminy, and the
  median-imputed low-beat example. The low-beat example has a negative score.
  These are plausibility checks, not observations or training samples.
