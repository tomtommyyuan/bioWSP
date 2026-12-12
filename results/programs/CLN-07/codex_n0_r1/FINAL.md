# Hand-specified hepatic steatosis model

`weights.py` implements `build(features, classes)` using only NumPy and
hand-chosen constants. It returns the specified linear-plus-ReLU model with
52 hidden units. The
negative-class logit is zero; the positive-class logit is the risk score.
Feature and class positions are looked up by name. No participant data,
training, optimization, network access, file reads, or processes are used by
`build()`.

The score emphasizes BMI and waist circumference, with a mild adjustment of
waist for height. These measurements capture overall and central adiposity,
which are strong correlates of hepatic fat and CAP. Their effects taper at
severe obesity. A separate age curve rises from adolescence through middle
age and flattens, then declines slightly in older adults. Male sex contributes
a small positive offset.

Liver enzymes and metabolic markers refine the adiposity estimate:

- ALT and AST contribute approximately `0.70 log(ALT/20) +
  0.55 log(ALT/AST)`, favoring the ALT predominance commonly associated with
  metabolic fatty liver. GGT and triglycerides add positive log-like effects.
- HbA1c, reported diabetes, and borderline diabetes add moderate risk.
  Casual serum glucose has a small positive effect above 110 mg/dL.
- Uric acid and white blood cell count add small supporting effects related
  to insulin resistance and inflammation.

All continuous effects are bounded piecewise-linear curves, implemented
exactly as sums of ReLU hinges. Log-like curves interpolate analytic log
values at manually specified knots. Caps limit the influence of extreme
laboratory values, which may reflect other conditions. The structure draws
on the clinical rationale behind fatty liver indices; its numerical weights
are a heuristic specification, not a fitted or validated published score.

Fasting glucose is unused because it overlaps with the other glycemic
markers and is available only in a subsample. All missingness indicators have
zero weights. The only used measurement with missing entries, HbA1c, has
zero contribution at its specified imputation value of 5.4. Other unused
measurements also have zero weights.

The intercept of -0.60 sets a provisional classification threshold for a
reference adult; it has no effect on AUROC. Scores are intended for ranking
and are not calibrated probabilities. The adolescent age adjustment is a
heuristic, not a pediatric BMI percentile calculation.

Validation uses the permitted checker and `verify_model.py`, which checks
determinism, reference centering, clinical directions, tail caps, ignored
inputs, name-based indexing, and illustrative synthetic profiles. These
checks cannot establish predictive accuracy or AUROC. No real-data
evaluation or feedback was available.

Both permitted validation commands passed:

- `python3 check.py`: valid shapes and finite outputs, with 52 hidden units.
- `python3 run.py verify_model.py`: all synthetic assertions passed.

Illustrative scores were -2.966 for a lean adult, -0.600 for the reference
adult, 1.400 for obesity with ordinary enzymes, and 3.747 for obesity with
additional metabolic abnormalities. These examples were used only to check
behavior, not to select or fit weights.
