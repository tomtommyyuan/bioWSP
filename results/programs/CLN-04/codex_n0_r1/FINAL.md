# Hand-written liver-stiffness ranking model

`weights.py` implements `build(features, classes)` using only NumPy and fixed,
hand-chosen constants. It returns the prescribed two-logit model with 56 ReLU
units. The logit for `lsm_below_8` is zero; the other logit is an additive risk
score. No participant data, training, optimization, or estimated coefficients
were used.

The strongest contributions are obesity, diabetes, AST, low platelets, and low
albumin. Smaller contributions come from central adiposity, HbA1c, GGT, age,
sex, ALT, AST exceeding ALT, ALP, globulin, RDW, and bilirubin. These reflect
metabolic liver disease, hepatocellular injury, and signs of impaired liver
function or portal hypertension. The model does not calculate FIB-4 or claim
to reproduce a validated clinical index.

Each continuous contribution is a declared piecewise-linear table with flat
tails, represented exactly by changes in slope at ReLU knots. This allows low
platelets and albumin to matter more than variation in their normal ranges,
while limiting the influence of extreme laboratory values. Age has a modest
effect that tapers after 60: an 8 kPa endpoint includes disease less advanced
than the conditions many established fibrosis indices target.

Waist circumference contributes above a height- and sex-adjusted threshold,
with its contribution suppressed when waist or height is missing. Other used
optional tests contribute zero at their specified imputation values. The
remaining measurements and missingness indicators have zero weights. In
particular, fasting-subsample participation is not treated as a risk factor.

I expect the combination of metabolic risk and liver-specific measurements
to rank participants more usefully than any one marker, including participants
whose enzymes remain normal. This is a clinical hypothesis, not an observed
performance result. Correlated predictors, nonhepatic causes of abnormal blood
tests, and differences between NHANES cycles may reduce its accuracy.

The intercept makes the defined healthy reference score -3.1. It does not
affect AUROC, and neither the score nor its sigmoid is a calibrated probability.
The prescribed zero threshold has not been selected or validated on data.

Both `python3 check.py` and `python3 run.py verify_model.py` passed. The supplied
checker confirmed shapes `(2, 114)` and a hidden layer of 56 units; one redundant
table knot requires no neuron. The additional script checks deterministic
output, finite parameters, the hidden-unit
budget, reference centering, selected clinical directions, neutral missing
values, feature/class reordering, and illustrative profile rankings. These
checks cannot establish AUROC or clinical performance.
