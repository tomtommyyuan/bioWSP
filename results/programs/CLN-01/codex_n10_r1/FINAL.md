The final model is in `weights.py`. It uses hand-written coefficients and six
ReLU units to rank the combined diabetes/prediabetes label. Its best observed
development AUROC was **0.8258** on 50,000 respondents, in evaluation 10 of 10.
This candidate was retained. No respondent records were accessed, and no
training, regression, optimization, or fitting to synthetic inputs was used.
Development scores were used only to compare manually specified candidates.

`build(features, classes)` returns deterministic NumPy arrays with shapes
`W0=(2,21)`, `b=(2,)`, `W1=(6,21)`, `b1=(6,)`, and `W2=(2,6)`.
It resolves feature and class positions by name. The no-diabetes logit is zero;
the diabetes logit is the risk score. The function performs no file access,
network access, or process creation.

The strongest contributions represent metabolic risk and existing morbidity:
high blood pressure (+0.72), high cholesterol (+0.55), BMI, age, and general
health. Vascular disease, walking difficulty, and male sex add smaller terms.
Physical activity, diet, education, and income receive modest coefficients
because their associations overlap with the stronger predictors.

The nonlinear terms reflect three epidemiological judgments:

- BMI contributes zero below 22, then rises by 0.11 per BMI unit through 30,
  by 0.05 through 40, and by 0.02 above 40. This avoids extrapolating a large
  constant obesity effect to extreme self-reported BMI values.
- Age contributes 0.22 per age-group step through group 9 (60–64), 0.06 through
  group 11 (70–74), and -0.08 thereafter. This approximates increasing adult
  prevalence followed by a late-life plateau and modest decline.
- General health contributes 0.55 per category from excellent through fair,
  then 0.30 from fair to poor. Very poor health can have many other causes.

Cholesterol screening (+0.95) and healthcare coverage (+0.10) also reflect the
opportunity to receive a diagnosis. The negative heavy-drinking coefficient
(-0.65) represents a possible survey association involving selection and changes
in behavior after diagnosis, not a causal protective effect. Small negative
coefficients for unhealthy days are conditional on general health and other
morbidity indicators; they allow for alternative causes of poor perceived
health. All coefficients are judgment-based, not estimated effects.

The development results below are exactly the reported metrics. Accuracy,
sensitivity, specificity, and predicted-positive share use `score > 0`.

| Evaluation | Manually chosen variant | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial nonlinear model | 0.8256 | 85.42% | 37.4% | 93.2% | 11.1% |
| 2 | Smaller age and BMI effects | 0.8250 | 86.69% | 17.3% | 97.9% | 4.2% |
| 3 | Initial model with diminishing general-health increments | 0.8253 | 83.14% | 51.6% | 88.3% | 17.3% |
| 4 | Evaluation 3 with stronger BMI slope and taper at 30 and 40 | 0.8254 | 77.48% | 68.8% | 78.9% | 27.8% |
| 5 | Evaluation 4 with faster early age rise and later plateau | 0.8249 | 79.89% | 63.2% | 82.6% | 23.8% |
| 6 | Initial model with stronger blood-pressure, cholesterol, and screening terms | 0.8250 | 81.68% | 57.8% | 85.6% | 20.5% |
| 7 | Fully linear model with modest conditional effects | 0.8224 | 85.85% | 27.0% | 95.4% | 7.7% |
| 8 | Initial model with age–hypertension and BMI–sex interactions | 0.8253 | 85.50% | 37.3% | 93.3% | 11.0% |
| 9 | Initial model with nonlinear unhealthy-day effects | 0.8255 | 85.40% | 36.1% | 93.4% | 10.7% |
| **10** | **Initial model with moderate BMI taper at 30 and 40; retained** | **0.8258** | **85.16%** | **39.7%** | **92.5%** | **12.0%** |

Evaluation 10 used source hash prefix `146e446bd8ad`. Subsequent cleanup removed
an unused helper and an unused branch and clarified comments; the numerical
arrays were unchanged. Their SHA256, computed by `verify_model.py`, is
`c0a30c97e673c8aef7055efde37904465268951b2f42a3abb854751dca7c8911`.

Validation uses `python3 check.py` and `python3 run.py verify_model.py`. The
latter checks determinism, finite values, feature/class reordering, and plausible
risk ordering for three invented respondents. It performs no parameter search.

The score is intended for ranking and has not been calibrated as a probability.
The final reference intercept is -6.10 before feature-centering adjustments;
its value does not affect AUROC. Threshold metrics vary substantially among
candidates because their score offsets differ. The 0.0002 AUROC advantage over
the initial model is small and may reflect sampling noise. Selection among ten
candidates also makes the best development result optimistic. No hidden-test
performance or statistically reliable improvement is claimed.
