# Hand-written bronchodilator response model

The final model is in `weights.py`. It predicts measured post-minus-pre FEV1
in **millilitres**, using a linear term and two ReLU units. Every weight and
threshold is hand-written. `build(features, classes)` uses only NumPy and its
arguments; it is deterministic and performs no fitting, file access, network
access, or process execution. Feature names determine column order. The
regression model does not use `classes`.

## Final model

The intercept is **145 mL**. Linear coefficients multiply the standardized
inputs supplied by the task; they must not be applied to raw measurements.

| Input | Linear coefficient (mL) |
|---|---:|
| age_years | -85 |
| sex_code | -15 |
| height_cm | 20 |
| baseline_fev1_ml | -35 |
| baseline_fvc_ml | 45 |
| baseline_pef_ml_s | -10 |
| baseline_fef25_75_ml_s | -5 |
| baseline_fev1_fvc | -5 |
| ever_100_cigarettes | 0 |
| current_smoker | 0 |
| wheeze_past_year | 10 |
| missing__ever_100_cigarettes | 0 |
| missing__current_smoker | 0 |

Writing standardized age as `a` and standardized FEV1/FVC as `r`, add:

```
45 * max(a - 0.5, 0) + 20 * max(-a - r - 0.5, 0)
```

Thus `W0` has shape `(1, 13)`, `b` has shape `(1,)`, `W1` has shape
`(2, 13)`, `b1` has shape `(2,)`, and `W2` has shape `(1, 2)`.
The output is not clipped: signed predictions, including negative values,
are allowed, consistent with the measured target.

## Rationale

Absolute FEV1 gains can be larger in people with larger lungs. Height, sex,
and baseline FVC provide modest lung-size effects. Lower FEV1 relative to
FVC, lower flows, and lower FEV1/FVC provide evidence of airflow limitation;
their effects are deliberately modest because limitation can be fixed.
Wheeze adds a small symptom-related increment.

Younger adults are assigned more reversibility than older adults with
otherwise similar standardized inputs. The first ReLU reduces the linear
age slope from -85 to -40 mL per standardized unit above age z = 0.5,
holding the second ReLU inactive. This is a standardized threshold, not a
claim about a specific age in years. The second ReLU adds a modest increment
when younger age and lower FEV1/FVC occur together. These are physiological
heuristics rather than estimated causal effects.

Smoking variables and their missingness flags receive zero weight: smoking
can accompany both active airway irritation and fixed obstruction, and a
missing survey response has no clear physiological effect. Avoiding those
assumptions may help transfer to a later survey cycle.

## Dev evaluations

All **10 of 10** permitted evaluations were used, each on 334 people.
Candidates were manually specified and compared using the reported aggregate
metrics. No individual examples or labels were accessed; no optimizer,
regression, gradient steps, or synthetic-data fitting was used.

| Call | Hand-written candidate | MAE (mL) | RMSE (mL) | R2 | Spearman |
|---:|---|---:|---:|---:|---:|
| 1 | Constant training median, 143 mL | 123.34 | 171.64 | -0.0252 | 0.0000 |
| 2 | Obstruction-heavy linear model; age -20, intercept 155 | 124.27 | 166.68 | 0.0331 | 0.2135 |
| 3 | Half of call 2's slopes; intercept 143 | 120.96 | 166.07 | 0.0403 | 0.2135 |
| 4 | More age and lung-size emphasis; age -40, intercept 145 | 109.43 | 150.00 | 0.2170 | 0.4682 |
| 5 | Ratio-centered alternative; age -30, ratio -40 | 114.54 | 154.42 | 0.1702 | 0.3913 |
| 6 | Call 4 with age coefficient -65 | 105.45 | 143.89 | 0.2795 | 0.5176 |
| 7 | Age -65 with stronger FEV1 deficit, demographic, and wheeze effects | 108.39 | 148.10 | 0.2367 | 0.4785 |
| 8 | Call 6 with age coefficient -85 | 105.02 | 142.05 | 0.2978 | 0.5285 |
| 9 | Call 8 plus the age ReLU | 102.87 | 140.28 | 0.3151 | 0.5314 |
| 10 | Call 9 with ratio coefficient -5 and the age/obstruction ReLU; **final** | **102.83** | **139.19** | **0.3258** | **0.5279** |

The final model has the lowest observed dev MAE, improving over the constant
reference by **20.51 mL (16.6%)**. Its 0.04 mL advantage over call 9 is very
small. These are development results used for model selection; hidden-test
performance and the stability of small differences are unknown.

## Validation

`python3 check.py` **passed** on the final file (SHA-256 prefix
`815db797daf8`), confirming the array shapes, finite weights, and evaluation
on random synthetic inputs. The final documentation and variable-name edits
did not change the weights evaluated in call 10. This checks implementation
validity, not clinical accuracy or hidden-test performance.
