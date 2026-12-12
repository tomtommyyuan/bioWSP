# Final model

`weights.py` defines the required deterministic NumPy `build(features, classes)`.
It returns `W0` (2, 25), `b` (2,), `W1` (9, 25), `b1` (9,), and `W2` (2, 9).
The alive-class logit is zero; the death-class logit contains the risk score.
Feature and class positions are resolved by name. Every coefficient and hinge
threshold was specified manually; no training, fitting, optimizers, or patient
data inspection was used. The build function performs no file, network, or
process operations.

The model combines these prognostic assumptions:

- Larger tumours, more positive nodes, and higher grade increase risk. Piecewise
  linear size and node effects remain increasing but have diminishing slopes.
- Age increases risk, with steeper slopes above standardized ages +0.50 and
  +1.40 to represent increasing all-cause mortality. A small young-age term
  attenuates the age benefit below -1.40; total age risk remains increasing.
- MKI67, AURKA, BIRC5, CCNB1, and MYBL2 form a proliferation score with weights
  0.20, 0.25, 0.175, 0.20, and 0.175. Its contribution is
  `0.60 * min(score, 0.50)`: high proliferation has a ceiling rather than an
  indefinitely increasing penalty. Prognosis within highly proliferative
  cancers can also depend on subtype and treatment sensitivity.
- ER/PR positivity, ESR1, PGR, BCL2, SCUBE2, BAG1, and GSTM1 lower risk;
  HER2 positivity, ERBB2, GRB7, MMP11, and CD68 raise it. Correlated expression
  measurements share modest contributions rather than each receiving a large
  independent effect.
- Missing size, node count, and grade add +0.10, +0.50, and -0.15 respectively.
  These offsets address median imputation: unknown nodes should not carry the
  same interpretation as observed node-negative disease, while an unknown
  grade imputed to the high median is modestly discounted.

These features represent disease extent, tumour biology, and age-related
mortality, which are relevant to the five-year all-cause outcome. The intercept
is an arbitrary ranking offset of -1.5; probabilities are not calibrated.

## Dev evaluations

All 10 permitted calls scored successfully, each on 407 people (95 deaths).
Variants were manually specified, and the highest dev AUROC determined the
final choice. Accuracy, sensitivity, and specificity below are the evaluator's
default-threshold results; only AUROC was the selection objective.

| Call | Manually specified variant | AUROC | Accuracy | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|
| 1 | Baseline clinical and molecular model | 0.7934 | 0.7961 | 0.295 | 0.949 |
| 2 | Baseline with expression contributions multiplied by 0.5 | 0.7860 | 0.7838 | 0.200 | 0.962 |
| 3 | Baseline with expression contributions multiplied by 1.5 | 0.7939 | 0.7666 | 0.305 | 0.907 |
| 4 | Call 3 with stronger age effects | 0.7907 | 0.7764 | 0.337 | 0.910 |
| 5 | Call 3 with node effects multiplied by 1.5 and size effects by 1.25 | 0.7944 | 0.7764 | 0.347 | 0.907 |
| 6 | Call 5 with weaker age effects | 0.7922 | 0.7813 | 0.347 | 0.913 |
| 7 | Call 5 with missingness offsets | 0.7945 | 0.7813 | 0.368 | 0.907 |
| 8 | Call 7 with proliferation slope reduced above +0.75 | 0.7976 | 0.7862 | 0.358 | 0.917 |
| 9 | Call 8 with binary receptor coefficients halved | 0.7943 | 0.7887 | 0.347 | 0.923 |
| **10** | **Call 8 with proliferation capped at +0.50; selected final model** | **0.8006** | **0.7961** | **0.347** | **0.933** |

The selected model's evaluated source hash prefix was `fb19941bc553`.
Only explanatory comments were edited after that evaluation; its arrays and
scores are unchanged. The final checked source hash prefix is `16d007734617`.
No hidden-test results were available. Dev selection
can make the reported AUROC optimistic, and the small differences between
several candidates do not establish a reliable advantage.

## Validation

`python3 check.py` passed for the final model, including the required interface
and synthetic execution. `python3 run.py verify_model.py` also passed, checking
determinism, finite weights, increasing
clinical risk, the proliferation plateau, feature/class reordering, and the
unknown-node adjustment on constructed inputs. These checks do not fit weights.
