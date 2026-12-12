# Hand-written liver-stiffness ranking model

`weights.py` implements `build(features, classes)` using NumPy alone. It returns
`W0` (2, 114), `b` (2,), `W1` (55, 114), `b1` (55,), and `W2` (2, 55).
The below-8-kPa logit is zero; the elevated-stiffness logit is the clinical score.
Feature and class positions are resolved by name.

Every coefficient, threshold, and spline knot was chosen manually from clinical
reasoning. There is no training, fitting, parameter search, participant data,
network access, or file/process access inside `build()`. The model is deterministic.

## What contributes to the score

The score adds bounded, piecewise-linear effects. Splines interpolate between
the listed points and remain constant beyond their endpoints. The ReLU layer
implements these functions exactly, without requiring preprocessing at inference.

| Predictor | Values in the supplied units | Score contributions at those values |
|---|---|---|
| Age | 20, 45, 65 | -0.60, 0, 0.30 |
| BMI | 18, 25, 30, 35, 45, 55 | -0.45, 0, 0.60, 1.15, 1.95, 2.35 |
| AST | 12, 25, 40, 80, 160, 320 | -0.55, 0, 0.62, 1.40, 2.10, 2.65 |
| ALT | 10, 25, 50, 100, 250 | -0.15, 0, 0.22, 0.40, 0.55 |
| GGT | 10, 25, 50, 100, 200, 400 | -0.22, 0, 0.35, 0.70, 1.02, 1.25 |
| Platelets | 40, 100, 150, 200, 250, 350 | 1.90, 1.35, 0.72, 0.25, 0, -0.15 |
| Albumin | 2.5, 3.3, 3.8, 4.2, 4.8 | 1.65, 0.95, 0.35, 0, -0.12 |

Male sex adds 0.25, reported diabetes adds 0.70, and reported borderline diabetes
adds 0.22. Additional terms are:

- Central adiposity: `0.020 * clip(waist - 0.5*height - 5*male - 5, 0, 40)`.
  A missing waist or height disables this contribution across plausible human
  measurements, using a negative offset of 300 per missing indicator.
- AST predominance: `0.012 * clip(AST - 0.8*ALT - 15, 0, 35)`.
- Glycemic severity: `0.30 * clip(HbA1c - 5.7 - diabetes - 0.4*borderline, 0, 3)`.
- Serum glucose: `0.0018 * clip(glucose - 140 - 70*diabetes - 30*borderline, 0, 110)`.
- Supporting abnormalities: globulin above 3.0 adds at most 0.33; ALP above 110
  adds at most 0.30; bilirubin above 1.3 adds at most 0.264; RDW above 13.5 adds
  at most 0.28; MCV above 96 adds at most 0.21. Their exact ramps are in the code.

Here `clip(z, 0, c)` means `min(max(z, 0), c)`. Other measurements have zero
weight. At the task's imputed values, optional laboratory measurements add no
risk. Missingness has no independent risk effect, and fasting-subsample selection
is not used as a predictor.

The baseline score is -3.5 for a 45-year-old woman with BMI 25, AST/ALT/GGT 25,
platelets 250, albumin 4.2, no diabetes, and no other activated terms. This manually
chosen intercept gives a low baseline score; it does not establish calibration
and has no effect on AUROC.

## Why this may rank elevated stiffness well

Obesity, abdominal adiposity, and diabetes capture the common metabolic pathway
to fibrosis, including people with normal aminotransferases. AST and GGT provide
additional evidence of liver injury. Low platelets and low albumin capture
features associated with more advanced liver disease and can raise the score
substantially even in a lean person without diabetes. AST predominance adds a
small signal without dividing by a potentially very small ALT.

Age contributes modestly and stops increasing at 65, limiting the age-driven
ranking of otherwise healthy older adults. Enzyme effects taper with increasing
values, and all continuous effects are capped so one extreme laboratory result
cannot dominate indefinitely. Glycemic thresholds rise in diagnosed diabetes to
reduce redundant contributions. Less specific markers receive small effects
because they also reflect many nonhepatic conditions.

This is a heuristic for the specified stiffness endpoint, not an implementation
of FIB-4 or another validated clinical score. Stiffness can increase for reasons
other than fibrosis, and the chosen weights may not transfer optimally to the
hidden NHANES cycle. Scores are not validated probabilities or diagnostic advice.

## Verification

- `python3 check.py`: **CHECK OK**, with 55 hidden units and finite valid arrays.
- `python3 run.py validate_model.py`: passed determinism, dimensions, expected
  clinical directions, saturation, missingness, feature-order independence,
  class-order handling, and synthetic-profile checks.

Synthetic scores ranged from -4.6786 for a healthy young adult to 2.3791 for a
lean adult with marked liver abnormalities. Obesity alone scored -1.9100;
an older man with obesity and diabetes scored -0.5350; adding liver abnormalities
to that profile raised the score to 1.7855. These examples check implementation
and clinical direction only. They were not used to fit or tune the model.
No real-data AUROC, accuracy, sensitivity, specificity, or positive-prediction
share was measured.
