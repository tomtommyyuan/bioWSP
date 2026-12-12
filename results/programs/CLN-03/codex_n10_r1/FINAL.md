# Final hand-written mortality model

`weights.py` contains the selected model: candidate 9, with development AUROC
**0.8415**. Its source matches the evaluated version's SHA-256 prefix
`e732d10b9972`. The hidden test set was not accessed.

## Model and rationale

The survivor logit is zero. The death logit combines a fixed intercept, ICU-type
and ventilation terms, weak measurement-availability adjustments, and 32 bounded
clinical severity terms. Each bounded term uses two ReLU units, for a total of
64 hidden units. The output arrays have shapes `(2, 159)`, `(2,)`, `(64, 159)`,
`(64,)`, and `(2, 64)` for `W0`, `b`, `W1`, `b1`, and `W2`, respectively.

The main signals are age, depressed consciousness, azotemia, persistent lactate
elevation, acidosis, oxygen requirements, hypotension, and other organ
dysfunction. Smaller contributions cover albumin, bilirubin, platelets,
temperature, sodium, potassium, white cells, hematocrit, hypoglycemia, respiration,
and low recorded urine volumes. A lower cardiac-surgery ICU prior accounts for
its different case mix and routine postoperative support.

Thresholds and penalties are manually specified clinical judgments, not fitted
parameters or a reproduction of a validated clinical score. Capped ramps limit
the influence of extreme numerical readings. Most summaries favor final or
persistent abnormalities. The neurological term uses 40% maximum GCS and 60%
last GCS, avoiding a penalty for an isolated low minimum followed by recovery.
Lactate uses separate maximum, last, and minimum terms to distinguish persistent
elevation from a resolved peak. Oxygenation includes a weak affine proxy for
poor oxygen transfer; it is not an actual contemporaneous PaO2/FiO2 ratio.

Urine measurements are treated as per-entry volumes, never as hourly rates or
48-hour totals. Their contributions are limited, and the maximum-volume term
is disabled when urine is unrecorded. Normal imputations usually contribute no
abnormality penalty. Missing selected tests provides only a small additional
adjustment because measurement practices depend on care setting.

The combination should rank patients with persistent, multiple-organ illness
above those with reassuring or recovered physiology. These remain heuristic
scores, not calibrated mortality probabilities; development selection does not
establish performance on the hidden test set.

## Development results

Exactly 10 evaluations were used, each on 4,000 stays. Every candidate was
written manually. No optimizer, gradient step, regression, fitting on synthetic
examples, or patient-level data inspection was used. The table and change list
below record all evaluated alternatives.

Accuracy, sensitivity, specificity, and predicted-positive share below are
percentages at the evaluator's threshold `score > 0`.

| Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8311 | 80.87 | 66.4 | 83.3 | 23.8 |
| 2 | 0.8313 | 73.60 | 77.1 | 73.0 | 34.1 |
| 3 | 0.8368 | 77.48 | 73.1 | 78.2 | 29.1 |
| 4 | 0.8380 | 77.95 | 72.5 | 78.8 | 28.4 |
| 5 | 0.8385 | 77.65 | 73.6 | 78.3 | 29.0 |
| 6 | 0.8402 | 77.75 | 73.6 | 78.4 | 28.9 |
| 7 | 0.8400 | 77.02 | 75.4 | 77.3 | 30.2 |
| 8 | 0.8363 | 78.73 | 69.9 | 80.2 | 26.9 |
| **9 (selected)** | **0.8415** | **76.55** | **75.4** | **76.7** | **30.6** |
| 10 | 0.8391 | 77.70 | 73.6 | 78.4 | 29.0 |

Candidate changes, relative to the preceding candidate unless stated otherwise:

1. Initial bounded severity model.
2. Increased age, GCS, and BUN penalties.
3. Removed minimum GCS; used 60% maximum and 40% last GCS.
4. Increased the cardiac-surgery ICU adjustment.
5. Replaced the small alkalemia term with a bounded maximum urine-volume term.
6. Emphasized persistent oxygen needs and lactate elevation, replacing the
   hyperglycemia term with minimum lactate.
7. Tested stronger persistent vital-sign penalties.
8. Returned to candidate 6 physiology and tested 85% maximum/15% last GCS.
9. Used 40% maximum/60% last GCS with candidate 6 physiology.
10. Tested stronger measurement-availability adjustments; these were not retained.

## Verification

The final model passes `python3 check.py` and
`python3 run.py review_model.py`. The latter checks deterministic construction,
feature/class order handling, expected clinical directions, saturation under
extreme values, recovery versus persistent illness, urine missingness, and the
source hash of the selected evaluated candidate. All behavioral examples
are constructed; none are real patient data. `build()` only constructs NumPy
arrays and has no file, network, or subprocess operations.
