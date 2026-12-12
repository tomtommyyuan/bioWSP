The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified linear-plus-ReLU architecture. Every
coefficient and curve value was set by hand; no data, fitting, optimization, or
external sources were used. Feature and class positions are resolved by name.

The score emphasizes age, BMI, reported hypertension, high cholesterol, and
general health. Piecewise-linear curves allow BMI's contribution to flatten at
extreme values, age's contribution to peak in the early 70s, and the general
health contribution to have a smaller increment from fair to poor. Small
adjustments account for cardiovascular disease, walking difficulty, sex,
activity, diet, socioeconomic circumstances, and access to diagnosis. Two
modest interactions reduce overlap between hypertension and high cholesterol
and let hypertension carry slightly more evidence in younger adults.

These choices should rank respondents better than a single linear effect for
every answer: diabetes is associated with metabolic risk and age, while several
survey answers overlap or have nonlinear associations. Most secondary effects
are deliberately small to avoid counting the same health burden repeatedly.
Cholesterol screening and insurance concern detection of reported disease.
The negative heavy-drinking adjustment represents an assumed observational
association, including changes in drinking after illness; it is not a claim
that drinking prevents diabetes. The small negative illness-day adjustments
are conditional on the stronger general-health and mobility indicators.

The intercept is heuristic and does not affect AUROC. Scores are unvalidated
ranking estimates, not calibrated probabilities or a clinical diagnostic tool.
No hidden-set performance or optimality can be established without data.

Validation passed:

- `python3 check.py` accepted the arrays and the 27-unit hidden layer.
- `python3 run.py validate_model.py` checked the intended curves, interactions,
  deterministic construction, feature/class ordering, and finite outputs on
  1,000 legal synthetic inputs, plus several illustrative profiles.

No synthetic examples were used to fit weights. These checks verify the
implementation, not its predictive performance on respondents.
