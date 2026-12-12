# Hand-written liver stiffness model

`weights.py` supplies `build(features, classes)`. It returns a deterministic
NumPy model with 47 ReLU units and the required two output logits. The
`lsm_below_8` logit is zero; the `lsm_8_or_more` logit is a hand-written risk
score. Feature and class positions are resolved by name.

Every coefficient and threshold was specified from clinical reasoning. No
participant data, training, regression, optimization, or scoring feedback was
used. The build function performs no file access, network access, or process
execution.

The score combines complementary signals:

- **Metabolic risk:** BMI, diabetes history, borderline diabetes, HbA1c, and a
  small serum glucose effect. A bounded waist term measures central adiposity
  relative to BMI and sex. Obesity and diabetes can increase risk even with
  normal aminotransferases.
- **Liver injury:** AST, GGT, a smaller ALT contribution, and a modest bounded
  AST-predominance term. The latter uses a difference rather than a ratio, so
  very low ALT cannot create an arbitrarily large score.
- **Fibrosis-associated findings:** low platelets and low albumin, with small
  supporting contributions from ALP, globulin, bilirubin, RDW, and MCV.
- **Demographics:** modest male-sex and age effects. Age stops contributing
  additional risk after 65, avoiding the strong age dependence of FIB-4 for
  this broader stiffness endpoint.

Continuous effects are piecewise linear and bounded. BMI has its steepest
effect from 25 to 35; AST and GGT have diminishing effects at high values;
platelets have a much steeper effect below 150 than within the normal range.
The model can therefore rank both metabolic disease with preserved liver
function and a less obese person with signs of more advanced disease.

Optional measurements are centered at their specified healthy imputation, so
an imputed value contributes zero. The waist missingness indicator explicitly
cancels both waist hinges, preventing imputed waist from interacting with a
person's recorded BMI. Missingness itself is not treated as evidence of disease.
Other measurements, including fasting-subsample glucose, have zero weights.

These choices are intended to improve ranking across a later NHANES cycle by
using established clinical relationships and limiting outlier effects. They
are heuristics, not fitted coefficients or an exact implementation of FIB-4,
NFS, or another published score. Stiffness can also reflect inflammation or
congestion, and a threshold of 8 kPa does not establish histologic fibrosis.
The intercept of -3.5 is only a heuristic operating point; it does not affect
AUROC. Neither probabilities nor the score-zero threshold are calibrated.

Validation is limited to the supplied structural checker and synthetic checks
of implementation and expected behavior. No empirical AUROC, sensitivity,
specificity, or accuracy can be inferred without the hidden evaluation.

Both permitted validation commands passed:

- `python3 check.py`: valid shapes and finite outputs, with 47 hidden units.
- `python3 run.py validate_model.py`: deterministic construction, feature/class
  reordering, expected risk directions, missing-value neutrality, bounded
  enzyme effects, and illustrative clinical profiles. These checks do not
  estimate predictive performance and did not alter any coefficient.
