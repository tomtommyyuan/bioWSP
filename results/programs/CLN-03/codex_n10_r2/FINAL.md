# Final hand-written mortality score

`weights.py` implements `build(features, classes)` using deterministic NumPy
arrays. The final model has 64 hidden ReLU units, representing 32 bounded
severity terms, plus a small linear contribution from ICU context, ventilation,
and three missingness indicators. The survivor logit is zero; the death logit
is the risk-ranking score. No parameters were trained or numerically fitted.

Each severity term has the form

`effect * clip((value - start) / (end - start), 0, 1)`.

Two ReLU units implement each term exactly. Reversing the endpoints represents
low-value risk. Saturation limits the influence of implausible extrema and
prevents a single laboratory outlier from dominating the score.

## Clinical rationale

- Age increases risk between 18 and 90 years and is bounded outside that range.
  Cardiac surgery recovery receives a lower baseline score, reflecting its
  frequent planned admissions and routine postoperative support.
- Latest measurements provide most of the physiology score. The best and latest
  GCS describe persistent neurologic dysfunction; a two-point allowance for
  recorded ventilation reduces the effect of intubation on the verbal component.
  The isolated GCS nadir is omitted.
- BUN, creatinine, lactate, bicarbonate, pH, bilirubin, AST, platelets, and albumin
  represent renal, perfusion, metabolic, hepatic, hematologic, and reserve-related
  risk. BUN has a diminishing slope at high values. Minimum, maximum, and latest
  lactate distinguish persistent elevation from a transient spike.
- Hypotension, abnormal heart rate, tachypnea, hypothermia, sodium abnormalities,
  hyperkalemia, and abnormal WBC contribute bounded penalties. Minimum heart and
  respiratory rates add a small signal for sustained tachycardia or tachypnea.
- Respiratory terms include latest oxygen support, hypoxemia, and an affine
  oxygenation-deficit proxy, `250 * FiO2_last - PaO2_last`. Missingness indicators
  suppress that paired proxy when either measurement is absent. This is only a
  proxy: the last measurements need not have been collected simultaneously.
- A low maximum charted urine entry has a modest contribution, disabled when
  urine was never recorded. Per-entry urine is not interpreted as a daily total.
  Invasive and noninvasive pressure contributions are individually modest because
  the two methods can measure the same underlying event.

These choices should rank persistent organ dysfunction above transient,
corrected abnormalities. All constants were specified by hand from clinical
reasoning. Only the evaluator's aggregate development metrics were observed.

## Development evaluations

All 10 permitted evaluations were used. Changes below are relative to the
indicated earlier candidate. Metrics are reproduced at the evaluator's precision;
accuracy, sensitivity, and specificity use the fixed threshold `score > 0`.

| Evaluation | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial bounded severity score | 0.8337 | 0.8522 | 0.481 | 0.914 | 14.2% |
| 2 | More emphasis on latest values and recovery | 0.8411 | 0.8630 | 0.424 | 0.936 | 11.6% |
| 3 | Persistent vital-sign abnormalities and reserve terms | 0.8437 | 0.8555 | 0.498 | 0.915 | 14.4% |
| 4 | Stronger monitoring and support context than 3 | 0.8350 | 0.8452 | 0.553 | 0.894 | 17.0% |
| 5 | From 3: intubation allowance in GCS, less oxygen-support weight | 0.8461 | 0.8668 | 0.398 | 0.944 | 10.4% |
| 6 | From 5: persistent lactate and AST replace glucose/HCT terms | 0.8465 | 0.8662 | 0.400 | 0.943 | 10.5% |
| 7 | Stronger reserve and persistent-GCS weighting than 6 | 0.8451 | 0.8622 | 0.449 | 0.931 | 12.3% |
| 8 | From 6: revised ICU-type context | 0.8468 | 0.8638 | 0.424 | 0.936 | 11.5% |
| 9 | From 8: latest values replace most extreme/latest blends | 0.8481 | 0.8672 | 0.401 | 0.944 | 10.5% |
| **10** | **From 9: bounded age and removal of isolated GCS nadir; selected** | **0.8489** | **0.8710** | **0.370** | **0.954** | **9.2%** |

The development set contained 4,000 stays, including 568 deaths. No hidden-test
evaluation was performed. Selection among these candidates may make the best
development AUROC optimistic, and the small differences between final candidates
do not establish statistical superiority. The score is intended for ranking;
its sigmoid has not been calibrated as a mortality probability.

## Final verification

- `python3 check.py`: passed; `W0` is `(2, 159)`, with 64 hidden units.
- `python3 run.py synthetic_check.py`: passed deterministic construction,
  expected severity directions, recovery behavior, bounded outlier contributions,
  and feature/class reordering checks. Synthetic inputs were used only for
  assertions, never for fitting.
- A temporary equivalence check confirmed that readability edits preserved every
  array from evaluation 10 exactly. The evaluated source had SHA-256 prefix
  `f4e7fe6b9303`; the final source has prefix `6e16c3330c1a`.

`build()` performs no file reads, network access, or process creation.
