# Hand-written BRFSS diabetes ranking model

The final model is `weights.py`, with `SELECTED_PROFILE = "bmi_emphasis"`.
It achieved the highest displayed development AUROC among the ten predefined
models: **0.8269** on 50,000 respondents. No hidden test results were available.

## Model and rationale

`build(features, classes)` returns deterministic NumPy arrays for the requested
architecture: `W0` (2, 21), `b` (2,), `W1` (17, 21), `b1` (17,), and `W2` (2, 17).
The `no_diabetes` logit is zero; the `diabetes` logit is the risk-ranking score.
Feature and class names determine array placement, so reordered input name lists
are supported. The builder performs no file access, network access, process
creation, random sampling, or training.

The final score adds manually specified contributions for all 21 survey answers.
Age, BMI, and general health use continuous piecewise-linear curves implemented
exactly with ReLU hinges. The remaining inputs enter linearly.

- Age increases risk through middle and older adulthood, then levels off with
  a modest decline in the oldest group. At age codes 1 through 13 its score
  contributions are `[-1.65, -1.35, -1.05, -0.75, -0.45, -0.20, 0, 0.20,
  0.36, 0.48, 0.56, 0.58, 0.48]`.
- BMI contributes `[-0.50, -0.50, 0, 0.55, 0.95, 1.25, 1.55, 1.60, 1.60]`
  at BMI values `[12, 20, 25, 30, 35, 40, 50, 60, 98]`, with linear interpolation.
  Increasing adiposity is a major type 2 diabetes risk signal. Flattening the
  upper tail prevents extreme self-reported BMI from dominating the score.
- General health categories excellent through poor contribute
  `[-1.45, -0.70, 0, 0.55, 0.70]`. Worsening reported health is informative,
  but the difference between fair and poor health is smaller because severe
  illness can reflect many conditions besides diabetes.
- High blood pressure and high cholesterol add 0.75 and 0.55, respectively.
  These capture cardiometabolic comorbidity. Cholesterol checking adds 1.15
  before reference centering, reflecting opportunities for detecting and
  reporting disease as well as underlying health differences.
- Smaller contributions cover vascular disease, walking difficulty, sex,
  activity, diet, smoking, health care access, illness days, education, and
  income. Small coefficients limit double-counting of correlated indicators.
  The negative heavy-drinking coefficient describes an assumed association
  with reported diagnosis, including differences in behavior after diagnosis;
  it does not assert that drinking prevents diabetes. The very small negative
  mental/physical illness-day coefficients likewise describe conditional
  ranking assumptions after general health and other indicators are included.

All curves and coefficients for all ten candidates were written before the first
development evaluation. Candidate differences represent fixed expert assumptions
about the relative strength of health status, adiposity, age, reported diagnosis,
and overlapping comorbidity. The fixed blend uses equal weights specified in
advance. No optimizer, regression, gradient update, or fitting on synthetic or
real records was used. Development feedback was used only to select among these
already specified models. All candidates remain in the source for reproducibility.

The intercept gives a score of -3.25 to the documented reference respondent:
an active, insured woman aged 50–54, BMI 25, good general health, some college,
income $35,000–50,000, fruit and vegetables daily, checked cholesterol, and no
listed adverse conditions or illness days. This is an approximate prior, not
an empirically calibrated probability. Changing only this intercept would not
change AUROC. No intercept or decision threshold was tuned.

## Development evaluations

Exactly 10 of the permitted 10 evaluations were used. Each evaluation used the
same separate development set of 50,000 respondents. Accuracy, sensitivity,
specificity, and predicted-positive share use the required threshold `score > 0`.
Values below reproduce the evaluator's displayed precision.

| Call | Profile | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---:|---|---:|---:|---:|---:|---:|
| 1 | linear_reference | 0.8224 | 0.8645 | 0.179 | 0.976 | 4.6% |
| 2 | balanced_curves | 0.8260 | 0.8663 | 0.123 | 0.987 | 2.8% |
| 3 | health_emphasis | 0.8234 | 0.8661 | 0.120 | 0.987 | 2.8% |
| 4 | metabolic_emphasis | 0.8258 | 0.8660 | 0.177 | 0.978 | 4.4% |
| 5 | age_emphasis | 0.8249 | 0.8666 | 0.148 | 0.983 | 3.5% |
| 6 | **bmi_emphasis (final)** | **0.8269** | **0.8667** | **0.177** | **0.978** | **4.3%** |
| 7 | reported_diagnosis | 0.8252 | 0.8652 | 0.078 | 0.993 | 1.7% |
| 8 | core_signals | 0.8253 | 0.8660 | 0.098 | 0.990 | 2.2% |
| 9 | age_interactions | 0.8260 | 0.8658 | 0.080 | 0.993 | 1.7% |
| 10 | expert_blend | 0.8261 | 0.8662 | 0.112 | 0.988 | 2.6% |

The final source restores exactly the model evaluated in call 6, whose reported
SHA-256 prefix was `c55979edd183`. Its AUROC is 0.0045 above the linear reference.
Small differences among the nonlinear candidates may reflect development-set
variation; selection does not establish superiority on the hidden test set.
The low sensitivity at the fixed zero threshold is a consequence of the chosen
score scale and intercept; the requested optimization target is ranking AUROC.

## Validation

`python3 run.py verify_model.py` checks the predefined models on constructed
inputs only: finite arrays, dimensions and hidden-layer bounds, reference score,
exact spline knot values, binary-age interaction algebra, feature/class reordering,
the fixed blend's arithmetic, and ordering of low- and high-risk examples.
These checks perform no fitting. `python3 check.py` validates the final selected
model in the provided sandbox.

Both commands passed after restoring the final model. The final checker reported
`CHECK OK`, hidden-layer width 17, and SHA-256 prefix `c55979edd183`, matching
development evaluation 6.
