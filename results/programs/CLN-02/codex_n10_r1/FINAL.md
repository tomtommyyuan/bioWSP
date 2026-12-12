# Final hand-written sepsis score

`weights.py` contains the selected model: evaluation 9, with development
**AUROC 0.7205**. Its SHA-256 prefix is `fca33814284c`, matching the evaluated
file and the final successful checker output. All 10 permitted development
evaluations were used; the hidden test set was not evaluated.

## Model and rationale

`build(features, classes)` returns NumPy arrays for the specified architecture:
`W0` has shape `(2, 80)`, `b` has shape `(2,)`, and the hidden layer has 58 ReLU
units. Feature and class positions are resolved by name. The no-sepsis logit is
zero; the sepsis logit is the risk score. Construction is deterministic and
uses no files, network, processes, training, regression, or optimization.
Every coefficient and threshold was specified by hand. Aggregate development
results were used to select among manually revised candidates.

Most terms have the form

```
effect * clip((value - normal) / (severe - normal), 0, 1)
```

Each such term uses two ReLU units. Reversing the endpoints expresses risk
from low values. Saturation limits the influence of extreme observations.

The largest physiological contributions come from fever, tachypnea, and
tachycardia: temperature rises from 37 to 39 C, respiration from 16 to 30/min,
and heart rate from 80 to 130/min, contributing at most 3.0, 1.5, and 1.2
points respectively. Smaller contributions cover leukocytosis or leukopenia,
hypothermia, hypotension, hypoxemia, oxygen requirements, elevated lactate,
acidosis, renal and liver abnormalities, thrombocytopenia, prolonged PTT,
hyperglycemia, anemia, and age. These signals represent inflammation and
organ dysfunction, while their limited weights recognize that many occur
in ICU patients without sepsis.

A further bounded bonus rewards combined inflammatory signs. With

```
z = (Temp - 37) + (HR - 90)/40 + (Resp - 20)/10
```

the bonus is `clip((z - 0.5)/2, 0, 1)`. Both this bonus and the individual
vital-sign contributions eventually saturate.

Four ICU-duration ramps span hours 1–8, 8–24, 24–120, and 120–336, contributing
at most 1.2, 0.6, 2.0, and 0.8 points. They provide a duration prior that can
also help rank later labeled hours after acute physiological signs subside.
Pre-ICU hospital duration adds at most 0.6 points over the first 120 hours.
Medical and surgical ICU indicators contribute +0.2 and -0.2 respectively.

Small additional terms encode whether temperature, lactate, WBC, total
bilirubin, FiO2, or pH was recorded in the current hour. These are weak
indicators of monitoring and diagnostic activity. Missingness flags are
interpreted as current-hour recording status, not as proof that a variable
has never been measured. The conceptual intercept is -5.5 before adding
recording-presence contributions; this offset does not affect AUROC.

The model uses only the provided current-hour vector, including its carried
values. It cannot recover trends, measurement age, antibiotic exposure,
culture results, or actual changes in SOFA. Its output is an uncalibrated
ranking score. Performance on the unseen test set remains unknown, and
selecting a candidate on the development set can make its reported AUROC
optimistic.

## Development results

All evaluations used the same 156,152-hour development set. Accuracy,
sensitivity, specificity, and predicted-positive share use `score > 0`.

| Evaluation | Manual revision | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Bounded physiology and modest duration prior | 0.6879 | 0.9183 | 0.236 | 0.934 | 7.0% |
| 2 | Stronger ICU duration prior | 0.6975 | 0.8031 | 0.500 | 0.810 | 19.7% |
| 3 | Emphasize inflammatory vital signs; smaller organ contributions | 0.7183 | 0.7383 | 0.610 | 0.741 | 26.7% |
| 4 | Version 3 with stronger measurement-presence contributions | 0.7159 | 0.4977 | 0.777 | 0.491 | 51.5% |
| 5 | Version 3 with weaker duration contributions | 0.7070 | 0.8690 | 0.373 | 0.880 | 12.5% |
| 6 | Broader ramps for subthreshold inflammation | 0.7153 | 0.3521 | 0.842 | 0.341 | 66.3% |
| 7 | Version 3 with stronger pre-ICU hospital duration prior | 0.7113 | 0.6706 | 0.652 | 0.671 | 33.6% |
| 8 | Stronger fever emphasis, weaker leukocytosis; intercept -5.5 | 0.7179 | 0.8923 | 0.384 | 0.904 | 10.3% |
| **9** | **Combined inflammatory-sign bonus; earlier ICU-duration rise; intercept -5.5** | **0.7205** | **0.8882** | **0.373** | **0.900** | **10.6%** |
| 10 | Version 9 with smaller nonspecific organ contributions and stronger BUN | 0.7185 | 0.8924 | 0.364 | 0.904 | 10.2% |

Versions 1–7 used conceptual intercept -3.8. Versions 8–10 used -5.5, so
their threshold-based metrics also reflect that intercept change. Selection
was based on AUROC, as required. Version 9 was restored exactly after the
last evaluation.

## Validation

- `python3 check.py` passed on the restored final model: 58 hidden units,
  correct shapes, and valid numerical outputs.
- `python3 run.py validate_model.py` passed synthetic checks for higher
  scores with inflammatory illness, saturation at extreme values,
  deterministic construction, and invariance to feature and class ordering.
  The illustrative normal and multisystem-illness scores were -3.1500 and
  5.2399. These checks use no patient data and perform no fitting.
