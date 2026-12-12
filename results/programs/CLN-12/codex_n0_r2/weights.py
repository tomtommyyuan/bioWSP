"""Fixed antepartum risk score; all coefficients are hand specified."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("ventilated_over_6h")
    negative = classes.index("not_ventilated_over_6h")
    if len(features) != 13 or len(idx) != 13 or len(classes) != 2:
        raise ValueError("Expected the task's 13 features and two classes")

    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    bias[positive] = -4.25  # Ranking offset, not a fitted probability calibration.
    rows, offsets, outputs = [], [], []

    def hinge(terms, offset, weight):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        rows.append(row)
        offsets.append(offset)
        outputs.append(weight)

    def ramp(name, lower, upper, slope):
        # slope * clip(x[name] - lower, 0, upper - lower)
        hinge({name: 1.0}, -lower, slope)
        hinge({name: 1.0}, -upper, -slope)

    def left_ramp(name, lower, upper, slope):
        # slope * clip(upper - x[name], 0, upper - lower)
        hinge({name: -1.0}, upper, slope)
        hinge({name: -1.0}, lower, -slope)

    # The supplied standardized endpoints encode absent/present indicators.
    # Chronic hypertension and pregestational diabetes increase prematurity
    # and neonatal respiratory morbidity; their effects dominate this score.
    ramp("RF_PDIAB", -0.11, 9.37, 1.10 / 9.48)
    ramp("RF_PHYPE", -0.17, 5.80, 1.25 / 5.97)

    # A shallow age U-curve, with additional risk at either extreme.
    # These are standardized-age knots, not estimated clinical thresholds.
    left_ramp("MAGER", -3.0, -0.60, 0.12)
    left_ramp("MAGER", -3.0, -1.50, 0.16)
    ramp("MAGER", 0.0, 3.0, 0.12)
    ramp("MAGER", 1.0, 3.0, 0.16)

    # Underweight relates to prematurity; obesity has a modest independent
    # contribution because diabetes and hypertension already enter above.
    left_ramp("BMI", -2.5, -1.10, 0.20)
    ramp("BMI", -0.35, 4.0, 0.12)
    ramp("BMI", 1.50, 4.0, 0.05)

    # Approximate zero and one prior live births from the supplied summary.
    # First births have higher risk; risk rises gently at high parity.
    left_ramp("PRIORLIVE", -0.85, -0.10, 0.28 / 0.75)
    ramp("PRIORLIVE", 1.40, 5.90, 0.09)

    # A previous death is a stronger recurrence signal than a previous
    # termination. Diminishing increments prevent rare large counts from
    # overwhelming the major medical risk factors.
    ramp("PRIORDEAD", -0.08, 5.82, 0.65 / 5.90)
    ramp("PRIORDEAD", 5.82, 17.62, 0.22 / 5.90)
    ramp("PRIORTERM", -0.48, 1.02, 0.12)
    ramp("PRIORTERM", 1.02, 4.02, 0.07)

    # Missing inputs are imputed states. Give reporting incompleteness only
    # a small, capped effect rather than treating it as a diagnosed disease.
    missing = {name: 1.0 for name in features if name.startswith("missing__")}
    hinge(missing, 0.0, 0.10)
    hinge(missing, -2.0, -0.10)

    w1 = np.asarray(rows, dtype=np.float64)
    b1 = np.asarray(offsets, dtype=np.float64)
    w2 = np.zeros((2, len(rows)), dtype=np.float64)
    w2[positive] = np.asarray(outputs, dtype=np.float64)
    assert 1 <= len(rows) <= 64
    assert positive != negative
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
