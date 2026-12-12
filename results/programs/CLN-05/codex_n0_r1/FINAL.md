# Hand-written coronary disease score

`weights.py` implements `build(features, classes)` with deterministic NumPy
arrays. Every coefficient and curve value is specified by hand. There is no
training, fitting, data access, randomness, network access, or subprocess use.
Feature and class positions are resolved by name.

The score represents a rough conditional log-odds ordering for **ever reporting
coronary heart disease or a heart attack**. Age, male sex, poor general health,
stroke, high cholesterol, high blood pressure, smoking history, and diabetes
raise the score. General health and functional limitations help because this
is a prevalent-disease label: illness can affect these answers after diagnosis.

The ReLU layer expresses hand-specified piecewise-linear curves. Age rises
strongly through middle age and more slowly in later life. General health has
an ordered effect, while physical unhealthy days have diminishing influence.
BMI has a weak, shallow U-shaped residual effect because much of its association
is already represented by diabetes, blood pressure, and other health answers.
Two small interactions narrow the male excess in older respondents and increase
the diabetes contribution slightly in women.

Exercise, diet, education, income, health coverage, and barriers to care have
small weights. The negative heavy-drinking coefficient represents a possible
cross-sectional association involving illness-related cessation and survivor
selection; it is not a claim that drinking prevents coronary disease. Likewise,
all coefficients describe conditional prediction judgments, not causal effects.

I expect ranking to benefit primarily from the strong established demographic
and vascular associations, with modest weights limiting double counting of
correlated health measures. The intercept is only a rough reference level;
probabilities and the zero-score decision threshold are not calibrated. The
reported overall prevalence alone cannot calibrate this model without the
covariate distribution. Hidden-test AUROC and other performance are unknown.

Validation: `python3 check.py` passed. It accepted the `(2, 21)` linear weights
and the 20-unit hidden layer and evaluated the model on synthetic inputs.
No real respondents or performance feedback were used.
