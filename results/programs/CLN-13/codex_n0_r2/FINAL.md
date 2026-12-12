# Hand-written bronchodilator response model

`weights.py` implements a deterministic NumPy model with eight ReLU units.
It predicts signed post-minus-pre FEV1 in **millilitres**. All weights are
hand-set; no data, training, fitting, external resources, or scoring feedback
were used. `build(features, classes)` uses feature names to place coefficients
and ignores `classes`, since this is regression.

Let each feature below denote its supplied standardized input. Define

```
obstruction = -0.55 * (baseline_fev1_fvc - 0.15)
              +0.30 * (baseline_fvc_ml - baseline_fev1_ml)
              -0.15 * (baseline_fef25_75_ml_s + 0.15)

prediction = 143
             +60 * clip(obstruction, -1.25, 2.00)
             +22 * clip(baseline_fvc_ml + 0.02, -1.92, 2.35)
             -20 * clip(age_years - 0.16, -2.02, 1.45)
             +10 * clip(wheeze_past_year + 0.54, 0.00, 2.40)
```

The FVC-minus-FEV1 term is a contrast of standardized inputs, not a subtraction
of raw lung volumes. Every clipped term is implemented exactly using
`clip(s, lo, hi) = lo + relu(s-lo) - relu(s-hi)`.

The supplied marginal-median reference receives 143 mL, the reported training
median response. This anchors the model to a sensible comparator for absolute
error; it does not guarantee that the median model prediction is 143 mL.
Lower FEV1/FVC and mid-expiratory flow, together with lower FEV1 relative to
FVC, raise the prediction because obstructed airways can have more reversible
narrowing. Combining these related signals limits duplicate contributions.
Larger measured FVC modestly raises the absolute response. Older age modestly
lowers it as a prior for a greater fixed component of obstruction, while
wheeze adds 24 mL between the supplied no/yes encodings.

Age and FVC effects saturate at their reported 1st and 99th percentiles. The
obstruction effect also saturates because severe obstruction need not be
reversible. The resulting mathematical output range is approximately
-3.24 to 379.10 mL; there is no explicit nonnegative-output constraint.
This deliberately conservative range targets typical responses and will
underpredict exceptionally large increases and most measured negative changes.

Measured FVC supplies the lung-size adjustment, so sex and height receive no
additional coefficients. Peak flow, smoking history, current smoking, and
their missingness indicators also receive zero weights: their independent
effects after accounting for age and obstruction are too uncertain to assign
extra adjustments without data. No causal interpretation is claimed.

The rationale is physiological and unvalidated. With no access to real
observations or scoring, improvement over the constant 143 mL comparator
cannot be established. Synthetic checks verify implementation only.

Validation completed successfully:

- `python3 check.py`: accepted the shapes, finite values, and eight-unit model.
- `python3 run.py verify_model.py`: checked the reference prediction, the
  clipped-term representation, bounds, determinism, and feature-order lookup.
  Illustrative synthetic predictions were 143.00 mL at the reference,
  77.74 mL for higher ratio and flows, 295.54 mL for younger age with
  obstruction and wheeze, and 200.74 mL for older age with obstruction and
  smaller FVC. These examples are not estimates of test-set performance.
