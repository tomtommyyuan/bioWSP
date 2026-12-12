# Final hand-written CHD/MI model

The final `weights.py` is the model from development evaluation 9, with SHA-256 prefix `2ff12e9d6210`. Its development AUROC was **0.8376**. Evaluation 7 tied at the displayed four-decimal precision; evaluation 9 was retained because its general-health effects are more restrained and its accuracy at the specified zero threshold was higher. Unrounded AUROCs were not available.

`build(features, classes)` returns deterministic NumPy arrays for the specified architecture: a linear term and 14 ReLU units. It looks up both features and classes by name, performs no I/O, and does not train or fit anything. All coefficients, knots, and changes between candidates were written manually. Development evaluations compared those choices; no respondent records were accessed, and no optimization or regression was performed, including on synthetic inputs.

The score ranks the likelihood of reporting an existing CHD or heart-attack diagnosis. Age, poorer general health, hypertension, high cholesterol, diabetes, smoking history, stroke, walking difficulty, and male sex increase the score. The principal binary coefficients are 0.70 for hypertension, 0.65 for high cholesterol, 0.50 for diabetes, 1.10 for stroke, 0.35 for smoking, 0.25 for walking difficulty, and 0.75 for male sex. These are approximate conditional log-odds associations, rather than marginal disease risks.

The hidden units implement additive piecewise-linear effects:

- Age groups 1 through 13 contribute `[0.72, 0.67, 0.82, 0.97, 1.22, 1.52, 1.87, 2.20, 2.52, 2.79, 3.02, 3.22, 3.47]`. This represents a low young-adult floor, a steeper middle-age increase, and a slower late-life increase. The small difference between the first two groups allows a floor of atypical or imperfectly reported disease in young adults.
- General-health categories 1 through 5 contribute `[0.52, 0.85, 1.45, 2.05, 2.35]`. The categories are ordinal, so equal spacing is not assumed.
- BMI contributes `-0.020 * min(BMI, 40)`. The small residual inverse association is bounded to avoid implausible extrapolation at extreme BMI after conditioning on diabetes, blood pressure, health, and disability.
- Physically unhealthy days contribute `0.015 * min(PhysHlth, 10)`, allowing diminishing additional information after accounting for general health and walking difficulty.

Other survey responses receive relatively small linear effects. Screening and coverage can affect whether disease has been diagnosed. Education and income can reflect social gradients in disease. Small inverse associations for heavy drinking, BMI, and mental-health days are conditional predictive assumptions in a cross-sectional survey; they are not claims that these exposures prevent disease. Diagnosed people may also change their behavior after an event. No interactions were retained.

The additive score has a manually chosen offset of -7.10 before the spline constants are folded into the returned bias. The offset does not affect AUROC. Neither probability calibration nor future cardiovascular-event prediction was evaluated. Results concern the task's unweighted, complete-case survey sample and are not estimates for a nationally representative population.

All 10 permitted development evaluations were used. Every row below contains the reported metrics on 40,218 respondents, including 3,759 positives. Accuracy, sensitivity, specificity, and predicted-positive share use `score > 0`.

| Evaluation | Hand-written candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Linear baseline | 0.8371 | 0.9073 | 0.108 | 0.990 | 1.9% |
| 2 | Baseline plus nonlinear age, health, BMI, and unhealthy days | 0.8373 | 0.9071 | 0.112 | 0.989 | 2.0% |
| 3 | Candidate 2 with stronger cholesterol, stroke, smoking, and sex effects; weaker diabetes, BP, disability, and several smaller effects | 0.8367 | 0.9056 | 0.152 | 0.983 | 2.9% |
| 4 | Candidate 2 with age attenuation of diabetes, hypertension, stroke, and sex effects | 0.8369 | 0.9079 | 0.086 | 0.993 | 1.5% |
| 5 | Candidate 2 with a 25% stronger age gradient around age group 9 | 0.8360 | 0.9058 | 0.140 | 0.985 | 2.7% |
| 6 | Candidate 2 with a 20% weaker age gradient around age group 9 | 0.8370 | 0.9077 | 0.094 | 0.992 | 1.6% |
| 7 | Candidate 2 with stronger diabetes, hypertension, cholesterol, stroke, and sex effects | **0.8376** | 0.9030 | 0.201 | 0.975 | 4.1% |
| 8 | Candidate 7 with general-health contributions `[0.52, 0.95, 1.80, 2.50, 2.85]` | 0.8370 | 0.8990 | 0.251 | 0.966 | 5.4% |
| 9 | Candidate 7 with general-health contributions `[0.52, 0.85, 1.45, 2.05, 2.35]`; final selection | **0.8376** | **0.9049** | **0.152** | **0.983** | **3.0%** |
| 10 | Candidate 9 with a modest negative age-by-general-health interaction represented by fixed splines | 0.8370 | 0.9061 | 0.135 | 0.986 | 2.6% |

The small AUROC differences do not establish statistically significant improvements. The hidden test set was not scored.

Final validation passed `python3 check.py`, which confirmed the restored candidate's hash, array shapes, finite outputs, and 14-unit hidden layer. `python3 run.py verify_model.py` also passed: hand-constructed profiles increased in score with older age, added vascular diagnoses, and poor health; reversing the feature and class orders preserved the score; repeated builds produced identical arrays. Synthetic scores for those four progressively higher-risk profiles were -6.69, -4.49, -2.64, and 0.69, respectively.
