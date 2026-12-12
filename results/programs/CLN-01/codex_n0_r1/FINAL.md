# Hand-written diabetes ranking model

`weights.py` implements `build(features, classes)` using only NumPy and fixed,
hand-selected constants. It returns the specified direct linear weights and a
25-unit ReLU layer. The no-diabetes logit is zero; the diabetes logit is an
additive risk score. Feature and class positions are resolved by name.

The strongest contributions are hypertension, high cholesterol, higher BMI,
age, and worse general health. These represent metabolic risk, accumulated
exposure, and health consequences of an existing diagnosis. Their weights are
moderate because these indicators overlap. Vascular disease, walking
difficulty, sex, activity, diet, education, and income provide smaller
adjustments.

The hidden layer implements hand-written piecewise-linear effects:

- BMI increases risk most through the overweight and common obesity ranges,
  with diminishing contributions at very high BMI and a cap above 60.
- Age rises through middle age, levels off around ages 65–79, and declines
  slightly in the oldest category to reflect reported prevalence and selection.
- General health uses category-specific increments, with a smaller increase
  from fair to poor health because severe illness has many other causes.
- Education and income have small category-specific gradients.

The target is a reported diagnosis, rather than future diabetes incidence.
Cholesterol screening and health coverage therefore carry positive detection
effects. Heavy alcohol consumption has a negative observational adjustment,
reflecting possible selection and behavior changes after diagnosis; it is not
a claim that drinking prevents diabetes. Poor mental- and physical-health days
have very small negative residual weights after general health and disability
are accounted for. These conditional associations are uncertain judgments.

The expected ranking advantage comes from combining several complementary
indicators while avoiding unlimited linear penalties or increases in the BMI
and age tails. No interactions were added without evidence to set their size.
The intercept places an illustrative reference profile at a score of -2.75;
it does not affect AUROC and is not empirically calibrated.

No real records, training, fitting, optimization, or performance feedback were
used. Both `python3 check.py` and `python3 run.py verify_model.py` passed.
The checks cover shapes and values, deterministic construction, fixed synthetic
profile ordering, nonlinear behavior, and feature/class permutation invariance.
Synthetic checks cannot establish AUROC, calibration, or the accuracy of the
zero-score decision threshold.
