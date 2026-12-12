# Hand-written diabetes risk model

`weights.py` implements `build(features, classes)` using only NumPy and fixed,
hand-chosen constants. It returns the requested linear weights and a 26-unit ReLU
layer. The diabetes-minus-no_diabetes score is an additive risk score; both
feature and class positions are resolved by name. There is no training, fitting,
randomness, file access, network access, or process creation inside `build()`.

The largest contributions are BMI, age, general health, hypertension, and high
cholesterol. ReLU hinges implement continuous piecewise-linear curves:

- BMI contributes increasingly through overweight and obesity, with diminishing
  increments above BMI 35-40. Very low BMI has a risk floor rather than an
  extrapolated, extremely negative score.
- Age uses the actual survey band codes. Its contribution increases through
  middle age, plateaus around ages 70-79, and decreases slightly at 80 or older.
- Worsening general health increases the score, with a smaller increment from
  fair to poor health because severe illness has many causes besides diabetes.

Other diagnoses, walking difficulty, male sex, and socioeconomic indicators
make smaller adjustments. Activity and dietary answers have small effects after
accounting for BMI and health. Smoking is only a weak positive indicator because
the question measures lifetime exposure rather than current smoking. Poor mental
and physical health days receive tiny negative conditional adjustments: general
health and walking difficulty already capture illness burden, and many unhealthy
days reflect other conditions. These adjustments are deliberately small.

Cholesterol screening and health coverage contribute to the likelihood of an
existing diagnosis being detected. The negative coefficient for reported heavy
drinking represents a hypothesized survey association, including behavior changes
after diagnosis and differences between respondents. It is not a protective
causal effect or a recommendation to drink.

I expect the model to rank respondents reasonably because it combines established
metabolic risk indicators with information about current illness and diagnosis
opportunity. Nonlinear curves avoid implausible extrapolation, while modest
weights on overlapping indicators limit double counting. Every coefficient and
curve was specified by judgment; none was estimated from respondent data or
selected using evaluation feedback.

The reference profile documented in `weights.py` has score -2.80. This intercept
does not affect AUROC. Neither it nor a sigmoid transformation of the score is
empirically calibrated; threshold-zero predictions are only a heuristic.

Both validation commands passed:

- `python3 check.py`: the supplied structural and synthetic checks accepted the
  arrays, including the 26-unit hidden layer.
- `python3 run.py validate_model.py`: deterministic construction, name-order
  invariance, finite outputs, intended curve behavior, and ordering of
  illustrative synthetic profiles all passed.

No real-data AUROC, accuracy, sensitivity, specificity, or predicted-positive
share is available before the hidden evaluation.
