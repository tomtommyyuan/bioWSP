# Hand-written NICU admission model

The final `weights.py` implements the requested model with a linear component
and 20 ReLU hidden units. `build(features, classes)` returns deterministic
NumPy arrays, uses names to identify inputs and classes, and performs no file
access, network access, process execution, training, or fitting.

The score combines these manually specified risk relationships:

- Pre-pregnancy diabetes and hypertension increase the score. Their weights
  correspond to approximate odds multipliers of 3.0 and 3.5, using the supplied
  standardized no-to-yes distances of 9.48 and 5.97.
- Age has a small adolescent penalty and increasing slopes at older ages.
  BMI has penalties for underweight and increasing obesity, with a gentler
  slope at its upper extreme.
- First births and high parity receive penalties. Prior deaths and other
  terminations increase risk, with diminishing increments.
- Additional terms represent older first-time mothers, high parity at a
  young age, and termination history before a first live birth. The extra
  termination-history contribution is capped at 0.36 score units.
- Missing measurements have separate effects. Their indicators suppress
  the corresponding measurement splines and interactions at the imputed
  values. The missing-BMI contribution is 0.80; each other missingness
  indicator contributes 0.15.

These are clinical and documentation-related hypotheses, not estimated
causal effects. The knots use the standardized scale described in `TASK.md`;
exact raw-unit age and BMI conversions were not available. The intercept is
hand-set to -2.4 and does not affect ranking. Probabilities and a classification
threshold have not been calibrated.

## Development evaluations

All 10 allowed calls were used. Each candidate was specified manually, and
only the evaluator's aggregate metrics were observed. No individual records,
labels, fitting procedure, or optimizer were accessed. Later candidates were
selected using development AUROC, so these scores are not independent test
estimates.

| Call | Candidate (changes relative to indicated call) | AUROC | Accuracy | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|
| 1 | Initial clinical splines and disease effects | 0.5778 | 0.9031 | 0.006 | 0.999 |
| 2 | 1: stronger first-birth and prior-loss effects, milder high-parity effects | 0.5780 | 0.9028 | 0.008 | 0.998 |
| 3 | 2: stronger disease/obesity effects, weaker age and underweight effects | 0.5772 | 0.8998 | 0.021 | 0.994 |
| 4 | 2: larger missingness effects | 0.5799 | 0.9027 | 0.008 | 0.998 |
| 5 | 4: much stronger first-birth effect, milder high-parity effects | 0.5758 | 0.9019 | 0.012 | 0.997 |
| 6 | 4: stronger prior-loss effects | 0.5797 | 0.9018 | 0.014 | 0.997 |
| 7 | 4: stronger older-age effects, young-age penalty limited to adolescents | 0.5806 | 0.9020 | 0.011 | 0.997 |
| 8 | 7: age–parity interactions | 0.5811 | 0.9015 | 0.013 | 0.996 |
| 9 | 8: bounded termination-history interaction with no prior live birth | 0.5813 | 0.9014 | 0.015 | 0.996 |
| **10** | **9: moderately stronger obesity and disease effects; final model** | **0.5818** | **0.8987** | **0.029** | **0.992** |

The final evaluated file's SHA-256 prefix is `7122fb21b87c`. Evaluation used
35,702 births from 2023, including 3,445 positives. The hidden 2024 test set
was not evaluated. The highest observed AUROC is modest; small differences
between candidates may not persist in the next year. Stable clinical risk
relationships, restrained interactions, and diminishing tail effects are
intended to support transfer across years without delivery-time information.

## Validation

`python3 check.py` verifies the final model's shapes, finite values, and
sandbox execution. `python3 run.py verify_model.py` checks determinism,
feature/class reordering, expected disease and history effects, age/BMI
curves, missing-value suppression, and an age–parity interaction using only
constructed inputs. Neither command consumes a development evaluation.
