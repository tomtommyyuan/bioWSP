The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified affine-plus-ReLU architecture, using
54 hidden units. Every coefficient and curve knot is hand specified; there
is no training, fitting, randomness, file access, network access, or process
creation in `build()`.

The positive-minus-negative logit is a centered additive steatosis score.
The hidden layer implements continuous piecewise-linear curves with constant
tails. Larger scores indicate stronger evidence for CAP at least 274 dB/m.

The main contributions are:

- **Adiposity and distribution:** BMI and waist provide the strongest evidence.
  Waist is partially adjusted for height; hip circumference has a small
  negative effect at fixed BMI and waist to represent peripheral fat storage.
  Effects flatten at very large body measurements.
- **Liver enzymes and triglycerides:** bounded approximations to logarithms
  contribute approximately `0.95 log(ALT) - 0.30 log(AST) + 0.40 log(GGT)
  + 0.65 log(triglycerides)`, each centered at its reference value. This
  combines an ALT signal with modest evidence from ALT predominance, GGT,
  and dyslipidemia. Capping limits the influence of extreme measurements
  caused by other diseases or an unusual blood draw.
- **Glycemia:** reported diabetes adds 0.42, and borderline diabetes adds
  0.18. HbA1c and serum glucose supply smaller, saturating effects. A diabetes
  history retains weight when current glucose is controlled.
- **Supporting information:** age increases risk through middle age and
  then flattens with a small decline after 65. Sex, sex-adjusted uric acid,
  and white blood cell count have modest contributions.

This structure draws on the clinical logic of the Fatty Liver Index and
ALT/AST-based steatosis indices, with independently chosen coefficients.
Adiposity and insulin resistance should provide complementary evidence to
liver enzymes, since steatosis can occur with normal enzymes. Continuous
age and height adjustments accommodate variation in age and body size;
they do not constitute a validated pediatric model. ALP is unused because
adolescent bone growth can raise it. Fasting glucose and its missingness
indicator are unused because the fasting subsample is incomplete and other
glycemic measurements are available. Missing optional predictors used by
the model contribute neutrally at their specified imputations.

All unspecified inputs have zero weights. The score is -0.35 for the
reference adult in `review_model.py`. This intercept is a hand-chosen
decision-threshold convention and has no effect on AUROC. Neither the
score nor its sigmoid is a calibrated probability.

Validation: `python3 check.py` passed the sandbox, shape, finite-value, and
synthetic-forward checks. `python3 run.py review_model.py` passed deterministic
construction, reference-score, directional-effect, saturation, missing-value,
unused-feature, and feature/class permutation checks. Its hand-constructed
examples also place obesity with normal enzymes above the reference adult,
and obesity with diabetes and elevated ALT higher still. These checks were
not used to fit or tune coefficients. No real participant data or outcome
feedback was accessed; test AUROC, accuracy, sensitivity, specificity, and
positive prediction share remain unknown.
