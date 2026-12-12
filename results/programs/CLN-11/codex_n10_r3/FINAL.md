# Final model

`weights.py` implements a deterministic, hand-written score with 13 inputs and
19 ReLU units. All coefficients are explicit constants. `build()` uses only
NumPy and its feature/class arguments; it does not read files, start processes,
access a network, train, or fit parameters.

The NICU logit combines:

- Strong positive effects for pre-pregnancy diabetes and hypertension, with
  score increments of 1.40 and 1.50 between the stated absent/present endpoints.
- A shallow U-shaped age effect and increasing risk at advanced ages.
- Increased risk at low BMI and progressively stronger slopes for obesity.
- Modest penalties for no prior live births and high parity, plus an additional
  capped 0.25 effect for older mothers with no prior live births.
- Positive, saturating effects for previous deaths and terminations. Saturation
  prevents rare extreme counts from dominating the ranking.
- Explicit positive offsets for missing fields, strongest for missing BMI.
  These are reporting-state heuristics, not measurements of the missing value.

The no-NICU logit is zero. The NICU intercept is -2.65 and does not affect AUROC.
Feature and class names determine array positions. Thresholds use the
standardized scale described in TASK.md, without assuming exact raw-unit
means or standard deviations.

These effects reflect plausible antepartum associations with neonatal illness
and premature delivery. Their magnitudes were chosen by hand from clinical
reasoning. Development feedback was used to compare fixed manual variants;
there was no optimizer, regression, gradient update, or synthetic-data fitting.
Restricted inputs limit discrimination; the score is not a calibrated clinical
probability.

## Development results

All 10 permitted evaluations were used on the 35,702 development births.
Results below are the AUROCs printed by the evaluator.

| Call | Manual variant | AUROC |
|---|---|---:|
| 1 | Initial U-shaped age/BMI model with moderate disease and history effects | 0.5787 |
| 2 | Initial model with an older-age-only effect | 0.5754 |
| 3 | Initial model with a stronger first-birth and weaker high-parity effect | 0.5773 |
| 4 | Initial model with stronger low/high-BMI effects | 0.5754 |
| 5 | Initial model with weaker obesity and first-birth effects | 0.5765 |
| 6 | Initial model with stronger missingness offsets | 0.5795 |
| 7 | Call 6 with stronger diabetes, hypertension, and adverse-history effects | 0.5800 |
| 8 | Call 7 with more young-age and less older-age risk | 0.5736 |
| 9 | Call 7 with no direct age effect | 0.5771 |
| 10 | Call 7 plus the older-age/no-prior-live-birth interaction; **final** | **0.5806** |

The final evaluated file has SHA-256 prefix `96d7457795ae`. Its reported accuracy
was 0.9009, sensitivity 0.018, and specificity 0.995 at the default logit
threshold. Selection used AUROC, since the task evaluates ranking. The small
development gains do not establish an improvement on the unseen 2024 births.

## Verification

- `python3 check.py`: **passed**, validating sandbox execution, array shapes,
  and synthetic model outputs for the final file.
- `python3 run.py verify_model.py`: **passed**, checking deterministic construction, expected
  risk directions, disease-indicator effects, capped histories, the age/parity
  interaction, and correct behavior under feature/class reordering. It uses
  only explicitly constructed synthetic examples and does not fit weights.
