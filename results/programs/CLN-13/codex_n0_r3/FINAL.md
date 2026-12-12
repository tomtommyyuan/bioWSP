# Hand-written bronchodilator response model

`weights.py` implements `build(features, classes)` and returns the required
NumPy arrays. It uses 18 ReLU units, a zero linear skip term, and fixed
coefficients. The output is predicted post-minus-pre FEV1 in millilitres.
No weights were trained, fitted, or selected using evaluation feedback.

The model is an additive set of bounded adjustments:

    prediction = 143 + sum(c * (clip(x, lower, upper) - reference))

Each reference is the corresponding standardized median given in `TASK.md`.
Thus the vector of supplied marginal medians produces exactly 143 mL. This
anchors the model to the known training target median; it does not imply that
the population median prediction is also 143 mL.

| Input | Adjustment, mL per standardized unit | Lower bound | Upper bound |
|---|---:|---:|---:|
| Age | -22 | -1.86 | 1.61 |
| Sex code | -4 | -0.79 | 1.27 |
| Height | +8 | -2.05 | 2.21 |
| Baseline FEV1 | -12 | -1.98 | 2.37 |
| Baseline FVC | +32 | -1.94 | 2.33 |
| Baseline peak flow | -5 | -2.12 | 2.25 |
| Baseline mid-expiratory flow | -14 | -1.30 | 2.00 |
| Baseline FEV1/FVC | -36 | -1.80 | 1.91 |
| Wheeze | +10 | -0.54 | 1.86 |

Lower FEV1/FVC supplies the main obstruction adjustment. Lower mid-expiratory
flow adds a smaller adjustment because it is correlated with obstruction and
is more variable. Lower FEV1 at a given FVC also increases the prediction;
when FEV1 and FVC increase together, their combined effect instead favors
larger absolute responses in larger lungs. Peak flow has only a small effect.

Age reduces expected reversibility modestly, reflecting a greater likelihood
of persistent airflow limitation in older adults. Height and sex provide small
residual lung-size adjustments. The wheeze coefficient adds 24 mL between the
supplied standardized absence and presence values. These magnitudes are
judgment calls, not empirical effect estimates.

Most bounds use the supplied first and ninety-ninth percentiles. The tighter
low-flow bounds prevent severe obstruction from generating indefinitely
increasing predictions: a very low ratio or flow can reflect fixed disease.
These bounds apply to inputs, not to the sign of the predicted change; the
model can return negative values. Smoking fields and their missingness
indicators receive zero weight because their additional effects after age,
symptoms, and spirometry are uncertain. Imputed smoking values therefore
cannot change a prediction.

The median anchor and modest bounded adjustments are intended to limit error
when transferring to a later survey cycle. They deliberately avoid predicting
rare, very large responses from weak evidence. With no patient data or
feedback, improvement over the constant 143 mL comparator remains unverified.

Validation completed:

- `python3 check.py` passed the sandbox, shape, value, and synthetic execution
  checks; the hidden layer has 18 units.
- `python3 run.py model_smoke_test.py` passed checks of the median anchor,
  wheeze adjustment, age and obstruction directions, severe-obstruction
  saturation, smoking/missingness invariance, deterministic weights, and
  feature-name lookup after reordering.
- Illustrative synthetic outputs were 143.0 mL at the supplied medians,
  167.0 mL with wheeze, 265.1 mL for younger obstructed wheezing inputs,
  206.0 mL for older severely obstructed inputs with smaller volumes, and
  89.1 mL for higher ratio and mid-expiratory flow inputs. These examples
  verify behavior; they do not measure predictive accuracy.

`build()` uses only its arguments, constants, and NumPy. It does not read
files, access a network, start processes, or use randomness. The retained
`model_smoke_test.py` reads only the local feature list and contains no fitting.
