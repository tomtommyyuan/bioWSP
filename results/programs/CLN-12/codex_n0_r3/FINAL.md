# Hand-written antepartum ventilation risk model

`weights.py` implements `build(features, classes)` using NumPy. It returns
the specified linear-plus-ReLU model with 30 hidden units. All coefficients,
knots, and missing-value defaults are fixed by hand. The function is
deterministic and performs no file access, network access, process execution,
training, or fitting. Feature and class positions are resolved by name.

The score adds clinically motivated risk contributions:

| Predictor | Hand-specified behavior |
| --- | --- |
| Pre-pregnancy hypertension | Approximately +1.35 when present; largest single contribution |
| Pre-pregnancy diabetes | Approximately +1.05 when present |
| Prior deaths | Approximately +0.85 for the first, smaller increments thereafter; capped at +1.35 |
| Other terminations | Modest, increasing contribution with a diminishing slope; capped near +0.55 |
| Prior live births | +0.30 for no prior live births; broad minimum at one through three; modest increase beyond three |
| Maternal age | Broad minimum in the twenties, increasing at both extremes and more steeply at advanced ages |
| Pre-pregnancy BMI | Increasing risk for underweight, obesity, and especially severe obesity |

Each nonlinear component is a bounded ramp represented by two ReLUs. Caps
keep very large counts or extreme measurements from dominating the ranking.
Thresholds use the standardized units supplied in the task. Approximate
count and binary spacings come from its published anchors; no unseen means,
standard deviations, or records are inferred or accessed.

When a field is missing, its flag suppresses the corresponding ramps at its
imputed median. A small fixed contribution replaces them: BMI 0.12, prior
live births 0.12, prior deaths 0.015, other terminations 0.05, diabetes 0.02,
and hypertension 0.06. Thus an unknown field is not treated as a measured
median or a confirmed diagnosis. These defaults are judgment calls, not
estimated missingness effects.

The rationale is that chronic hypertension and diabetes increase the risk
of neonatal respiratory morbidity, partly through earlier delivery, while
obstetric history and age/BMI extremes provide weaker antepartum signals.
Simple additive effects and bounded tails should be reasonably stable
across adjacent years. The model uses none of the excluded delivery or
neonatal variables.

The negative-class logit is zero; the positive-class logit is the additive
score plus an arbitrary -4 intercept. Only ranking is intended. Scores are
not validated or calibrated clinical probabilities. Actual AUROC is unknown:
there is no real-data evaluation or performance feedback in this task.

Both permitted validation commands passed:

- `python3 check.py`: CHECK OK; valid arrays and sandbox execution, with
  `W0` shape (2, 13) and 30 hidden units.
- `python3 run.py verify_model.py`: fixed synthetic checks passed for
  coefficient encoding, risk directions, saturation, missing-value handling,
  determinism, and feature/class reordering.

These checks do not fit or select weights and provide no AUROC estimate.
