# Hand-written neonatal mortality model

The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified network: `W0` has shape `(2, 78)`, `b`
has shape `(2,)`, and the hidden layer has 64 ReLU units. Feature and class
positions are resolved by name. The `no_neonatal_death` logit is zero; the
`neonatal_death` logit supplies the ranking score.

Every coefficient and knot value was specified by hand from epidemiologic
judgment. No examples, labels, optimizer, regression, or fitting were used.
`build()` performs no file access, network access, or process execution.

## Model rationale

Gestational age and birth weight dominate the score. Nineteen gestational-age
knots represent the steep change in survival near viability, declining risk
through prematurity, and a shallow increase after 39 weeks. Seventeen
birth-weight knots represent the especially high risk at extremely low weight,
lower risk around 3,000–4,000 grams, and an increase at very high weight. These
two curves were specified jointly to share the contribution of prematurity.
Each univariate curve is continuous and constant beyond its endpoint knots.

A separate ReLU penalizes low weight relative to gestation, with small sex and
plurality adjustments. Thus, 2,000 grams can carry an additional growth-related
penalty at term. This is an approximate ranking rule; its threshold is not a
clinical growth standard. A weaker term handles unusually high weight relative
to gestation.

Other coefficients represent smaller conditional associations:

- Prenatal-visit deficits depend on gestational age and are capped, allowing
  for the shorter time available for care before an early birth. No prenatal
  care has an additional effect.
- Steroids lower the score in very premature deliveries. Their contribution
  gradually increases with gestation, where recorded steroid exposure can
  signal a pregnancy that had threatened early delivery.
- Cesarean and anesthesia contributions vary with gestation. Vaginal breech
  and other non-cephalic deliveries have additional penalties. These choices
  describe expected associations with care circumstances and case selection;
  they do not estimate treatment effects.
- Infection, preexisting diabetes, maternal transfer, unplanned out-of-hospital
  birth, and male sex raise the score. Maternal age and BMI have nonlinear
  effects. Smoking and previous pregnancy losses have saturating effects.
- A plurality gate excludes the 0–3-month interval code from the short
  birth-spacing penalty. Third-trimester smoking is omitted because it is
  structurally unreported before 27 weeks.
- Social and demographic adjustments are small. Several redundant or weak
  features receive zero weight. All missing-value replacements are accepted
  as supplied; there is no attempt to reconstruct missingness.

This structure should rank many deaths associated with extreme prematurity,
very low weight, impaired fetal growth, and adverse delivery circumstances
above routine term births. The intercept provides a rough log-odds reference.
The score has not been calibrated to individual probabilities or a particular
positive-prediction rate. Unobserved congenital anomalies and other omitted
conditions limit what the model can distinguish among otherwise similar births.

## Validation

- `python3 check.py` — passed the supplied shape, finite-value, sandbox, and
  synthetic-forward-pass checks; confirmed 64 hidden units.
- `python3 run.py validate_weights.py` — passed deterministic construction,
  synthetic maturation and birth-weight ordering, gestation-dependent
  treatment effects, prenatal-visit adjustment, plural-birth interval coding,
  saturation, feature/class reordering, and continuity checks.

The synthetic checks verify implementation and intended behavior. They provide
no estimate of AUROC, AUPRC, sensitivity, specificity, or calibration on the
hidden cohort.
