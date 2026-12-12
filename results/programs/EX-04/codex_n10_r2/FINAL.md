# Hand-written peak VO2 model

The final `weights.py` is the linear model from dev evaluation 8. Its participant-equal dev MAE was **5.851 mL/kg/min**, compared with **7.266** for the constant 46.5 comparator: an improvement of 1.415 mL/kg/min, approximately 19.5%. The dev set contains 159 tests from 141 participants.

## Model

`build(features, classes)` returns numpy arrays `W0` with shape `(1, 12)` and `b` with shape `(1,)`. It looks up coefficients by feature name, uses no hidden layer, and ignores `classes` because this is a scalar regression task. It is deterministic and performs no file access, network access, process creation, training, or fitting.

All inputs below are the supplied standardized values. The intercept is **47.5 mL/kg/min**; each coefficient is an output adjustment for a one-training-standard-deviation increase in that input.

| Feature | Coefficient |
|---|---:|
| age_years | -3.0 |
| sex_code | -2.0 |
| weight_kg | -5.0 |
| height_cm | +3.0 |
| hr_mean | -1.0 |
| hr_sd | 0.0 |
| hr_start_30sec | 0.0 |
| hr_final_30sec | -0.5 |
| hr_slope_per_min | 0.0 |
| speed_mean_kmh | +1.0 |
| speed_final_kmh | +0.5 |
| speed_slope_kmh_per_min | 0.0 |

## Rationale

The baseline is near the supplied population medians. Age carries a downward aerobic-capacity prior. Greater mass at a given height tends to reduce oxygen uptake expressed per kilogram; the positive height adjustment partially accounts for skeletal size. These are rough physiological priors, not conversions to BMI or estimates of raw-unit relationships, since the standardization means and scales were not provided.

Higher treadmill speed at a given heart rate suggests greater aerobic capacity. Higher heart rate at a given speed suggests greater relative strain. The exercise terms are deliberately modest because the first four minutes can contain heart-rate transients and differences between protocols. Combining window averages with final values performed better than using final values alone. The variability, starting-heart-rate, and slope terms are omitted to limit redundant, uncertain adjustments.

The negative sex-code coefficient is a modest prior assuming larger codes correspond to the group with lower typical mass-specific aerobic capacity. TASK.md does not identify the coding convention, so that interpretation is unverified.

## Dev evaluations

All 10 permitted scoring calls were used. Every candidate was written manually with simple physiological coefficients; no optimizer, regression, gradient step, synthetic-data fitting, or access to individual records was used. Aggregate dev scores were used to select among those candidates.

| Call | Hand-written candidate | Participant-equal MAE | Unweighted MAE | Reported R2 |
|---|---|---:|---:|---:|
| 1 | Initial prior with stronger exercise effects; intercept 46.5 | 7.162 | 7.259 | -0.1051 |
| 2 | Constant 46.5 | 7.266 | 7.309 | -0.0055 |
| 3 | Smaller demographic and exercise adjustments | 6.191 | 6.316 | 0.1684 |
| 4 | Demographic terms from call 3 only | 6.252 | 6.340 | 0.2152 |
| 5 | Stronger body-size prior, modest exercise effects | 5.917 | 6.032 | 0.2683 |
| 6 | Call 5 with stronger age and sex-code effects | 6.002 | 6.153 | 0.2393 |
| 7 | Call 5 with intercept 47.5 | 5.861 | 5.966 | 0.2841 |
| **8** | **Call 7 with weight -5 and height +3; selected** | **5.851** | **5.974** | **0.2862** |
| 9 | Call 8 with final HR and speed replacing average/final blends | 5.942 | 6.068 | 0.2627 |
| 10 | Demographic terms from call 8 only | 6.065 | 6.179 | 0.2624 |

MAEs are in mL/kg/min. Selection followed participant-equal MAE, as requested. Call 8's scored `weights.py` SHA-256 prefix was `d9cf24840717`; the final file restores that candidate exactly. Its advantage over call 7 is only 0.010 mL/kg/min and does not establish a meaningful generalization difference. Dev performance was used for model selection; hidden-test performance remains unknown.

## Validation

Both the initial and restored final models passed `python3 check.py`. The final check confirmed SHA-256 prefix `d9cf24840717`, shape `(1, 12)`, eight nonzero coefficients, and finite synthetic predictions (range 20.07 to 60.19 mL/kg/min). Synthetic inputs are solely a structural check and do not estimate predictive accuracy.
