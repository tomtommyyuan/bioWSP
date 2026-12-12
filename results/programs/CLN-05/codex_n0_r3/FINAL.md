# Hand-written CHD/MI ranking model

`weights.py` provides a deterministic NumPy `build(features, classes)` function.
All coefficients are hand-written constants; there is no training, fitting,
data access, network access, or process creation inside `build()`.

The model combines linear effects with 21 ReLU units that express age and
general-health curves, modest age interactions, a bounded BMI effect, and
diminishing contributions from additional physically unhealthy days. Features
and classes are located by name. The two logits are symmetric, so their
difference is the intended ranking score.

Age, male sex, previous stroke, high cholesterol, hypertension, diabetes,
smoking history, and poor general health increase the score. Age increases
most rapidly in middle age and flattens in older groups. Vascular histories
have slightly larger relative effects in younger respondents. Walking
difficulty and unhealthy days add smaller contributions because they overlap
with general health.

Diet, activity, education, income, and access to care receive modest weights.
BMI has only a small conditional effect after accounting for metabolic
diagnoses and reported health; low BMI adds a small frailty signal, and the
effect stops changing above BMI 40. Cholesterol screening and health coverage
contribute to the likelihood of a recorded diagnosis. The small inverse
heavy-drinking association represents possible behavior changes and selection
after illness, not a claim that drinking prevents coronary disease.

These choices should help rank respondents because they combine established
vascular risk factors with consequences and correlates of an existing
diagnosis. This predicts self-reported disease history, not future events or
causal treatment effects. The intercept is a rough judgment and does not
affect AUROC; scores are not calibrated clinical probabilities. Performance
and calibration on the hidden data remain unknown.

Validation passed with both `python3 check.py` and
`python3 run.py validate_model.py`. The supplied checker accepted all shapes
and values and ran synthetic inputs successfully. The additional checks passed
for clinically distinct synthetic profiles, feature/class order invariance,
monotonic age and health effects, and determinism. They neither estimate
parameters nor measure predictive performance on real respondents.
