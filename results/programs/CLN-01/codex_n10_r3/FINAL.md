# Final model

`weights.py` contains the completed deterministic NumPy `build(features, classes)`.
It returns `W0`, `b`, `W1`, `b1`, and `W2`, with 10 ReLU units. The
`no_diabetes` logit is zero; the `diabetes` logit is the risk score. Feature and
class positions are resolved by name. The selected file's SHA-256 prefix is
`32577cbbe2b4`, identical to development evaluation 6.

Every coefficient and knot was specified by hand. There was no training,
regression, optimization, or access to respondent records. `build()` only
constructs arrays: it performs no file access, network access, process execution,
or random sampling. Ten permitted development evaluations compared manually
specified epidemiologic hypotheses; the model with the highest reported AUROC
was restored unchanged.

## What the score represents

- **Metabolic diagnoses:** hypertension and high cholesterol have strong positive
  contributions. At age group 8 their contributions are 0.85 and 0.65. These
  contributions decrease by 0.045 and 0.020 per age group, respectively, because
  these diagnoses become more common and less distinctive at older ages. Two
  ReLU units implement these binary-by-age interactions exactly on the stated
  input domain.
- **BMI:** the score is flat below 20, rises by 0.10 per BMI unit from 20 to 30,
  by 0.08 from 30 to 40, and by 0.04 from 40 to 55, then levels off. This preserves
  obesity's strong association while limiting extrapolation at extreme values.
- **Age:** the main age contribution increases by 0.30 per age group through
  group 8, then by 0.20 through group 10, and declines by 0.08 thereafter.
  This reflects rising midlife prevalence and flattening or decline among the
  oldest survey respondents. The diagnosis interactions also modify this effect.
- **Self-rated health:** successive worsening categories add 0.65, 0.65, 0.45,
  and 0.15. Poor health captures diagnosed disease and comorbidity, with less
  additional information at the most severe category.
- **Other answers:** vascular disease, walking difficulty, male sex, and lower
  socioeconomic position contribute modestly. Activity and diet have small
  contributions. Poor-health-day counts have very small negative conditional
  effects, avoiding excessive weight on nonspecific illness once general health
  and mobility are included. Smoking and inability to afford a doctor receive
  zero independent weight in this specification.
- **Survey ascertainment:** cholesterol screening and health coverage can affect
  whether diabetes is detected and reported. The negative heavy-drinking term
  represents an expected cross-sectional association, including behavior changes
  after diagnosis; it is not a causal claim or health recommendation.

These assumptions should separate adults with clustered metabolic risk and
reported illness from younger, healthier adults. The nonlinear terms account for
patterns a single linear slope would miss. The intercept is a hand-set reference
score of -2.65 and does not affect AUROC. Scores are intended for ranking; their
logistic transforms have not been calibrated as probabilities.

## Development results

All results below are the evaluator's reported, rounded values on 50,000
respondents. Sensitivity, specificity, accuracy, and predicted-positive share use
the required threshold `score > 0`.

| Call | Hand-written alternative | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Initial nonlinear additive model | 0.8256 | 0.8656 | 0.222 | 0.970 | 5.7% |
| 2 | Call 1 with smaller BMI effects | 0.8247 | 0.8666 | 0.180 | 0.978 | 4.4% |
| 3 | Call 1 with stronger self-rated-health effects | 0.8249 | 0.8629 | 0.261 | 0.960 | 7.1% |
| 4 | Call 1 with smaller age effects | 0.8251 | 0.8664 | 0.191 | 0.976 | 4.8% |
| 5 | Call 1 with stronger metabolic diagnoses and less nonspecific illness/activity weight | 0.8256 | 0.8642 | 0.244 | 0.964 | 6.5% |
| **6** | **Call 5 with age-dependent diagnosis effects; final model** | **0.8258** | **0.8658** | **0.214** | **0.971** | **5.4%** |
| 7 | Call 6 with stronger obesity association at younger ages | 0.8246 | 0.8670 | 0.197 | 0.975 | 4.9% |
| 8 | Call 6 with strongest BMI gradient between 25 and 35 | 0.8255 | 0.8638 | 0.250 | 0.963 | 6.6% |
| 9 | Call 6 with smaller excellent-to-very-good and larger very-good-to-good health increments | 0.8257 | 0.8658 | 0.214 | 0.971 | 5.4% |
| 10 | Call 6 with stronger self-rated-health association at older ages | 0.8250 | 0.8652 | 0.223 | 0.969 | 5.8% |

The selected model's development AUROC is **0.8258**, accuracy **86.58%**,
sensitivity **21.4%**, specificity **97.1%**, and predicted-positive share
**5.4%**. The fixed zero threshold has low sensitivity; it was not optimized
because the task prioritizes ranking. The small AUROC differences between
alternatives do not establish a statistically reliable advantage. Selecting on
the development set can also introduce optimism. No hidden-test result is known.

## Validation

- `python3 check.py` passed on the restored final file: `W0 (2, 21)`,
  `b (2,)`, `W1 (10, 21)`, `b1 (10,)`, and `W2 (2, 10)`.
- `python3 run.py validate_synthetic.py` passed. It checks deterministic, finite
  arrays; all 4,524 combinations of coded age, integer BMI, hypertension, and
  cholesterol status; nondecreasing BMI and self-rated-health risk; positive
  diagnosis effects; and invariance to feature and class reordering.
- Four constructed profiles have increasing scores: healthy young adult
  **-6.365**, reference adult **-2.650**, middle-aged adult with metabolic risk
  **-0.685**, and older adult with several risk factors **0.480**.

All synthetic checks use constructed inputs only and do not fit parameters.
Exactly **10 of 10** permitted development evaluations were used.
