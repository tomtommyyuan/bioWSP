# Final model

`weights.py` contains a deterministic, hand-specified NumPy model with the
required `build(features, classes)` interface. It uses a linear component and
11 ReLU units. Feature and class positions are resolved by name. The negative
class logit is zero; the positive class logit is the risk score, with an
arbitrary intercept of -4.2. No records were inspected and no weights were
fitted. All coefficients and breakpoints were manually chosen; development
AUROC was used to compare the ten versions below.

The final model is version 9, with development **AUROC 0.5882** on 35,702 births
(796 positives). The evaluator's weights-file hash prefix is `6e8eb87220aa`.

## What the score does

- Pre-pregnancy diabetes and hypertension increase the score by approximately
  1.3 and 1.5, respectively, when changing from absent to present. The
  standardized binary-input gaps in TASK.md supply the scale conversion.
- Age has a modest positive slope, with an additional increase above 1.5
  standardized units.
- BMI increases risk above -0.6 standardized units; below that point the
  slope reverses, allowing underweight to carry risk as well.
- Nulliparity and high parity both increase risk. The high-parity contribution
  begins above approximately two prior live births and stops increasing at
  approximately six.
- Prior deaths and other terminations increase risk, with their contributions
  capped at approximately two and three events, respectively. The approximate
  count conversions use the standardized values supplied in TASK.md.
- Missing BMI adds 1.0. Any missing obstetric-history field adds 0.8 in total;
  either missing chronic-disease field adds 0.5 in total. Within each group,
  correlated missing flags receive a single increment.

These choices encode plausible antepartum pathways to prematurity and neonatal
respiratory morbidity: maternal chronic disease, maternal age and nutritional
extremes, and adverse reproductive history. Caps prevent extreme history
counts from overwhelming the score. Missingness effects recognize that an
imputed median is not an observed measurement; their association with the
outcome may reflect reporting or care patterns rather than a causal effect.
The model uses only the 13 allowed inputs.

## Development evaluations

All ten allowed scoring calls succeeded. Each version used manually specified
clinical assumptions; no optimizer, gradient calculation, regression, or
synthetic-data fitting was used.

| Call | Main specification | AUROC | Accuracy | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|
| 1 | Age/BMI extremes, first birth and high parity, moderate disease and missingness effects | 0.5722 | 0.9777 | 0.000 | 1.000 |
| 2 | Increasing age and BMI, protective prior live births | 0.5745 | 0.9777 | 0.000 | 1.000 |
| 3 | Greater young-age, underweight, high-parity and prior-loss effects | 0.5775 | 0.9777 | 0.000 | 1.000 |
| 4 | Version 3 with no missingness increments | 0.5692 | 0.9777 | 0.000 | 1.000 |
| 5 | Smaller age/BMI/parity/termination effects, stronger disease and missingness effects | 0.5775 | 0.9777 | 0.000 | 1.000 |
| 6 | Version 3 age/parity/termination effects, stronger obesity, disease and missingness effects | 0.5831 | 0.9776 | 0.001 | 1.000 |
| 7 | Version 6 with protective prior live births before the high-parity increase | 0.5763 | 0.9776 | 0.001 | 1.000 |
| 8 | Version 6 with a capped, monotonically increasing prior-live-birth effect | 0.5800 | 0.9776 | 0.000 | 1.000 |
| **9** | **Version 6 with modest increasing-age effects; final selection** | **0.5882** | **0.9776** | **0.001** | **1.000** |
| 10 | Version 9 with larger age and BMI slopes | 0.5847 | 0.9775 | 0.003 | 1.000 |

Metrics are reported at the evaluator's printed precision. High accuracy mainly
reflects the rare positive class. The intercept is not calibrated, and the
default class threshold has very low sensitivity; the intended output is a
ranking, evaluated by AUROC. The hidden 2024 test set was not evaluated. Small
development differences may not persist into that year.

## Validation

The final model passed `python3 check.py`, which validates the interface,
array shapes, finite values, and model execution on synthetic inputs. The
restored final file matches the hash reported for development evaluation 9.
