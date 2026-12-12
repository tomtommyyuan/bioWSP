# Final hand-written mortality ranking model

The final model is in `weights.py`. Its `build(features, classes)` function
returns deterministic NumPy arrays for the specified architecture: `W0` has
shape `(2, 159)`, `b` has shape `(2,)`, and the hidden layer uses 64 ReLU units.
The survivor logit is zero; the death logit is the severity score.

All thresholds and weights were specified manually from clinical reasoning.
There was no training, regression, optimization, access to patient records, or
fitting to synthetic examples. Ten aggregate dev evaluations were used to
compare hand-written variants. Candidate 9, with the highest reported dev
AUROC, was restored as the final model.

## What the model does

The hidden layer implements 32 bounded severity terms. Each uses two ReLUs to
compute `points * clip(z, 0, 1)`, where `z` measures an abnormality relative to
a clinical threshold. The caps prevent extreme outliers from dominating the
ranking. Age, ICU type, ventilation, and three small lab-missingness terms
contribute directly to the score.

- **Neurologic status:** low last GCS is a major risk factor. A separate term
  penalizes a low maximum GCS, indicating that normal consciousness was never
  documented. The last-GCS term is attenuated in cardiac-surgery recovery
  patients because postoperative sedation can lower GCS.
- **Age and organ dysfunction:** age contributes 0.04 score units per year.
  BUN has a stronger initial slope and a flatter slope at high values.
  Creatinine, bilirubin, albumin, and platelets describe renal, hepatic,
  nutritional/inflammatory, and hematologic abnormalities.
- **Persistent physiologic abnormalities:** last recorded lactate, pH,
  bicarbonate, blood pressures, heart rate, respiratory rate, temperature,
  white count, sodium, potassium, and glucose contribute bounded penalties.
  Both high and low abnormalities are represented where appropriate. Last
  values generally performed better than blends containing extrema.
- **Respiratory support and oxygenation:** ventilation, last FiO2, and low last
  SaO2 contribute. An affine deficit, `200 * FiO2_last - PaO2_last`, approximates
  the P/F < 200 boundary. This is only a proxy: the last PaO2 and FiO2 need not
  have been measured simultaneously.
- **Urine and measurement context:** low urine output receives a small penalty
  based on maximum and last charted entries. No hourly rate or daily total is
  inferred from these summaries. Missing albumin, bilirubin, and lactate each
  have a small negative contribution, reflecting the possible information in
  whether these tests were ordered.

These terms should help rank patients because persistent impaired consciousness,
organ dysfunction, shock, and respiratory failure are associated with mortality.
The approach limits the influence of transient abnormalities, correlated
measurements, and outliers. ICU type and the GCS adjustment help account for
routine postoperative care. The output is a ranking score, not a calibrated
mortality probability.

## Dev results

All evaluations used the specified 4,000-stay dev set. Threshold metrics use
`score > 0`. There were exactly 10 successful dev calls, with no calls remaining.

| Call | Hand-written variant | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial bounded organ-severity score | 0.8334 | 0.8363 | 0.532 | 0.887 | 17.3% |
| 2 | More emphasis on last values; removed GCS minimum | 0.8401 | 0.8555 | 0.481 | 0.918 | 13.9% |
| 3 | Stronger neurologic/renal terms; less overlapping acid-base weight | 0.8414 | 0.8380 | 0.565 | 0.883 | 18.1% |
| 4 | Last-value physiology; retained maximum GCS and urine summary | 0.8431 | 0.8470 | 0.548 | 0.897 | 16.7% |
| 5 | Stronger ICU-type, ventilation, and lab-measurement adjustments | 0.8413 | 0.8380 | 0.585 | 0.880 | 18.6% |
| 6 | Candidate 4 with penalties for more moderate vital abnormalities | 0.8421 | 0.8343 | 0.599 | 0.873 | 19.4% |
| 7 | Candidate 4 with stronger age, albumin, and bilirubin effects | 0.8434 | 0.8385 | 0.579 | 0.881 | 18.4% |
| 8 | Candidate 7 with cardiac-surgery GCS adjustment | 0.8440 | 0.8415 | 0.567 | 0.887 | 17.8% |
| **9** | **Candidate 8 with separate, stronger last and maximum GCS terms; final** | **0.8464** | **0.8283** | **0.641** | **0.859** | **21.2%** |
| 10 | Candidate 9 with a capped peak-lactate term replacing glucose | 0.8460 | 0.8270 | 0.653 | 0.856 | 21.6% |

The final model's evaluated source SHA-256 prefix is `028cefe73e45`.
The hidden test set was not evaluated. Dev results were used for model selection
and therefore are not an independent estimate of final test performance.

## Validation

- `python3 check.py` validates the model's shapes, finite values, sandbox
  compatibility, and execution on random synthetic inputs.
- `python3 run.py synthetic_checks.py` checks deterministic construction,
  feature/class-name mapping, saturation of extreme values, and expected score
  directions for invented examples of coma, shock, renal dysfunction, respiratory
  failure, and multiorgan failure. No fitting is performed by this script.
