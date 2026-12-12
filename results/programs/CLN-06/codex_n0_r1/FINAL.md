# Hand-written neonatal mortality model

`weights.py` implements `build(features, classes)` using NumPy. It returns
`W0`, `b`, `W1`, `b1`, and `W2`, with 55 ReLU hidden units. The survival-class
logit is zero; the neonatal-death logit is the ranking score. Feature and class
positions are resolved by name. Every coefficient is a manually chosen constant;
there is no training, fitting, randomness, file access, network access, or process
execution inside `build()`.

## Model rationale

Gestational age and birth weight dominate the score. Continuous piecewise-linear
curves represent the steep increase in risk at very early gestations and very low
weights, the flatter region around normal term birth, and smaller increases at
post-term gestations and very high weights. Their joint contributions are moderated
because prematurity and low birth weight overlap substantially.

Two additional hinges compare birth weight with approximate lower growth envelopes
that depend on gestational age. These distinguish a small term infant from an
appropriately sized premature infant. The envelopes are explicit heuristic lines,
not estimated growth charts or clinical percentile classifications.

Smaller terms describe maternal conditions, prenatal care, pregnancy history,
infection, presentation, delivery circumstances, sex, and plurality. Steroid
exposure, cesarean delivery, anesthesia, chorioamnionitis, male sex, and birth outside
a hospital have additional associations that vary with prematurity. Breech or other
non-cephalic vaginal delivery and cesarean delivery without neuraxial anesthesia
have interaction terms. These are predictive judgments about clinical severity and
care circumstances; the coefficients do not estimate causal treatment effects.

Several choices address the certificate's coding and correlated inputs:

- Expected prenatal visits depend on pregnancy duration and when care began.
  Visits above that expectation receive no additional protective weight.
- A 3-month interval for a later-delivered multiple is not penalized as a short
  interval between pregnancies.
- Smoking reports are combined and capped. Third-trimester smoking is unused
  because it is filled with zero for births before 27 weeks.
- Extreme smoking, BMI, previous-loss counts, and several other contributions are
  capped. Weak or redundant features can have zero coefficients.
- Social and demographic terms are small relative to maturity and growth. Their
  coefficients describe hypothesized residual associations, not biological effects.

I expect this model to rank infants usefully because profound immaturity and very
low birth weight account for a large share of neonatal mortality. Growth relative
to gestation and delivery circumstances can further distinguish infants with
similar maturity. The remaining adjustments are deliberately modest because much
of their marginal association is already captured by gestation and weight.

## Validation and limits

Both permitted validation commands completed successfully:

- `python3 check.py`: accepted array shapes, finite values, sandbox execution,
  and the hidden-layer size.
- `python3 run.py verify_model.py`: checked determinism, feature/class reordering,
  an independently calculated reference score, decreasing risk across constructed
  maturity profiles, selected adverse term scenarios, gestation-dependent gates,
  the multiple-birth interval code, saturation, and finite scores on a broad grid.

These checks use only synthetic inputs and do not measure predictive performance.
No real births, labels, optimization, or scoring feedback were used. AUROC, AUPRC,
calibration, sensitivity, and specificity remain unknown. The intercept supplies
only a rough log-odds reference; neither probabilities nor the score-zero threshold
are validated. Congenital anomalies and immediate neonatal condition are unavailable,
so some deaths will remain difficult to distinguish from apparently healthy births.
