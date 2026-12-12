# Hand-specified neonatal mortality model

`weights.py` implements `build(features, classes)` using NumPy. It returns
`W0`, `b`, `W1`, `b1`, and `W2`, with 47 ReLU hidden units. The survivor logit
is zero; the neonatal-death logit is the risk score. Feature and class names
determine the array mapping. Every coefficient and curve anchor was set by
hand. Building the model is deterministic and does not read files, access
the network, or start processes.

Gestational age and birth weight dominate the score. Separate piecewise
linear contributions give a steep decline in risk near viability, a slower
decline through later prematurity, and a broad minimum near 39–40 weeks and
3,000–4,000 grams. Small increases cover post-term gestation and macrosomia.
The two curves are intended as joint contributions; adding two full marginal
mortality curves would count much of the same risk twice.

Two additional hinges penalize low weight relative to gestation, with a
stronger slope for severe deficits. Their approximate lower-weight envelope
is adjusted for plurality and sex. This allows a small term infant to rank
above an appropriately grown term infant, while allowing a premature infant
of the same weight to have a different risk. The envelope is a hand-chosen
approximation, not a published percentile chart.

Smaller adjustments cover maternal disease, infection, prenatal care,
smoking, delivery circumstances, and social associations. Age and BMI have
nonlinear effects. Smoking and previous pregnancy-loss counts have capped
contributions. Low prenatal-visit counts are interpreted relative to the
length of gestation, and additional visits beyond the approximate schedule
do not provide unlimited protection. Demographic coefficients are small
descriptive associations, not biological explanations.

Several delivery associations depend on context. Steroids and cesarean
delivery lower the score increasingly at very early gestations, reflecting
both treatment and selection for active care. Nonhospital delivery receives
an additional increment with prematurity. Non-cephalic vaginal delivery
receives an increment beyond presentation alone. These predictive choices
are not estimates of causal treatment effects.

Structural coding receives explicit attention: the interval value for an
earlier infant in a multiple delivery does not trigger the short-interval
penalty. Third-trimester smoking is unused because its universal zero fill
before 27 weeks cannot distinguish nonsmoking from an unavailable trimester.
Other weak or redundant features have zero coefficients.

I expect the ranking to benefit primarily from the large, established
maturity and size gradients, with the remaining terms distinguishing infants
within those groups. Modest conditional adjustments limit double counting
of maternal risks already expressed through prematurity or birth weight.
The reference term score is about -7.46, on an approximate log-odds scale;
probabilities and the zero threshold have not been empirically calibrated.
Unobserved congenital anomalies, imputed inputs, and unlinked deaths limit
what the supplied features can predict.

Validation completed:

- `python3 check.py` passed shape, finite-value, and synthetic execution checks.
- `python3 run.py validate_model.py` passed deterministic-build and name-mapping
  checks, maturity/size ranking checks, treatment-context checks, and checks
  for structural codes and capped contributions.

The synthetic examples were used only for behavioral assertions. No fitting,
optimization, real-data evaluation, or AUROC/AUPRC estimation was performed.
