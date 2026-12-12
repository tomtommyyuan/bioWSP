The final model is in `weights.py`. `build(features, classes)` returns NumPy
arrays for the specified linear-plus-ReLU architecture, with eight hidden
units. All coefficients and thresholds are hand-written; there is no fitting,
randomness, file access, network access, or process creation in `build()`.

The prediction is in millilitres. It starts at 143 mL for the supplied
standardized median feature profile. Its adjustments are:

| Input | Adjustment per standardized unit | Input caps |
|---|---:|---:|
| Baseline FEV1/FVC | -45 mL | -2.0 to +1.5 |
| Baseline FVC | +35 mL | -2.0 to +2.0 |
| Age | -20 mL | -1.8 to +1.6 |
| Baseline FEF25–75 | -8 mL | -1.5 to +2.0 |
| Wheeze in the past year | +18 mL | None; binary status |

Each adjustment is centered on that feature's supplied median. The wheeze
coefficient corresponds to approximately 43 mL for present versus absent.
Pairs of ReLU units implement the continuous-input caps exactly.

Lower FEV1/FVC suggests more obstruction and potential improvement. Larger FVC
allows a larger absolute volume response. Younger age and wheeze modestly favor
reversible airway narrowing. Low mid-expiratory flow adds a small supporting
signal. Caps limit extrapolation, particularly for severe obstruction that may
reflect fixed disease. The coefficients deliberately keep adjustments modest
relative to the 143 mL anchor because baseline measurements cannot reveal an
individual's reversible fraction reliably.

The remaining inputs have zero weights. Lung size and obstruction already have
direct predictors; strong additional effects for correlated measurements or
demographics could count the same information repeatedly. Smoking status alone
does not reliably distinguish reversible narrowing from fixed damage, so it
and its missingness indicators are unused.

Negative measured changes remain valid outcomes. There is no target
transformation or removal of negative outcomes. For the supplied binary wheeze
values the bounded model predicts positive conditional responses; it does not
attempt to predict unpredictable negative measurement variation.

Both validation commands passed: `python3 check.py` for the required sandbox,
shape, and synthetic forward-pass checks, and `python3 run.py verify_model.py`
for reference-profile, direction, cap, feature-order, and determinism checks.
No real observations or scores are available, so improvement over the constant
comparator and hidden test MAE cannot be established here.
