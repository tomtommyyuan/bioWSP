# Hand-written antepartum NICU model

`weights.py` defines `build(features, classes)` and returns the required
NumPy arrays for a model with 39 ReLU hidden units. Feature and class positions
are resolved by name. Every knot and risk effect is specified by hand; the
remaining weights are derived algebraically from those constants. There is no
training, fitting, randomness, file access, network access, or process creation
inside `build()`.

## What the score does

The NICU logit combines bounded, piecewise-linear risk contributions. The
no-NICU logit is zero, so the NICU logit is the ranking score.

- Maternal age has a modest U-shaped effect, increasing more steeply at
  advanced ages.
- BMI has a U-shaped effect, with increased risk for low BMI and progressive
  increases through obesity.
- One prior live birth is the lowest-risk parity reference. No prior live
  births adds 0.17 to the score, and high parity adds a modest increasing effect.
- One prior death adds 0.55. One prior other termination adds 0.12. Further
  events add diminishing increments.
- Pre-pregnancy diabetes adds 1.25 and pre-pregnancy hypertension adds 1.10.
  Their standardized binary coordinates are mapped back to an approximate
  absent/present contrast before applying these effects.
- An interaction adds up to 0.18 for advanced maternal age with no prior live
  births.

The univariate curves become constant beyond their outer knots, preventing
extreme history counts or anthropometric values from overwhelming the score.
Missingness flags disable the corresponding measurement curves and substitute
small, explicit risk contributions. Missing parity also disables the age/parity
interaction. These missingness effects are conservative judgment calls, not
estimated associations.

## Why this may rank births usefully

Pre-pregnancy diabetes and hypertension are strong clinical predictors of
neonatal morbidity and medically indicated early delivery. Age, BMI, and
obstetric history provide weaker additional signals. Their nonlinear curves
represent risk patterns that a simple linear model would miss, including
underweight and the difference between first birth and high parity. The model
uses only the allowed antepartum inputs.

The standardized thresholds are approximate choices informed by the supplied
feature summaries, not recovered raw-unit transformations. No effect size or
probability calibration has been established on these births. The intercept
is fixed at -2.70 before adding the curves and does not affect AUROC.

## Validation

- `python3 check.py` passed the sandbox, shape, finite-value, and synthetic
  forward-pass checks: `W0` is `(2, 13)` and the hidden layer has 39 units.
- `python3 run.py probe_model.py` passed synthetic checks of representative
  risk contrasts, replacement of missing measurements, deterministic output,
  and invariance to reordering the supplied feature and class lists.

No real births were inspected or scored. AUROC and performance in later years
remain unmeasured, as required by the task's no-feedback setting.
