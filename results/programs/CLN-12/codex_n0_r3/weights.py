"""Hand-specified antepartum risk score; no fitting or data access."""

import numpy as np


def build(features, classes):
    expected_features = {
        "MAGER", "BMI", "PRIORLIVE", "PRIORDEAD", "PRIORTERM",
        "RF_PDIAB", "RF_PHYPE", "missing__BMI", "missing__PRIORLIVE",
        "missing__PRIORDEAD", "missing__PRIORTERM", "missing__RF_PDIAB",
        "missing__RF_PHYPE",
    }
    expected_classes = {"not_ventilated_over_6h", "ventilated_over_6h"}
    if len(features) != 13 or set(features) != expected_features:
        raise ValueError("Expected the thirteen antepartum features")
    if len(classes) != 2 or set(classes) != expected_classes:
        raise ValueError("Expected the two ventilation classes")

    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("ventilated_over_6h")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    # Only differences between scores matter; this is not calibration.
    b[positive] = -4.0

    rows, biases, output_weights = [], [], []

    def ramp(name, start, stop, slope, direction=1.0):
        """Add slope * clip(direction*x - start, 0, stop-start).

        Two ReLUs implement each bounded ramp. For a missing field, its
        contractual median input and missingness flag deactivate both ReLUs;
        W0 supplies a small default contribution instead. The gate of 100 is
        a structural constant, not a risk coefficient.
        """
        missing_name = "missing__" + name
        for threshold, weight in ((start, slope), (stop, -slope)):
            row = np.zeros(len(features), dtype=np.float64)
            row[idx[name]] = direction
            if missing_name in idx:
                row[idx[missing_name]] = -100.0
            rows.append(row)
            biases.append(-threshold)
            output_weights.append(weight)

    # Age: broad minimum in the mid-to-late twenties; gradual increases at
    # either extreme, with an additional slope at very young/advanced ages.
    # All knots are expressed directly in the supplied standardized units.
    ramp("MAGER", 0.65, 2.70, 0.22, direction=-1.0)
    ramp("MAGER", 1.90, 2.70, 0.12, direction=-1.0)
    ramp("MAGER", 0.40, 3.20, 0.22)
    ramp("MAGER", 1.30, 3.20, 0.23)

    # BMI: underweight and obesity both raise risk, and severe obesity has
    # an additional slope. These are approximate clinical regions, not
    # recovered raw BMI cutoffs or quantiles estimated from unseen data.
    ramp("BMI", 0.90, 2.10, 0.35, direction=-1.0)
    ramp("BMI", -0.45, 3.50, 0.16)
    ramp("BMI", 1.00, 3.50, 0.13)

    # The supplied PRIORLIVE anchors suggest about 0.75 standardized units
    # per birth: zero at -0.85 and one at -0.10. Nulliparity gets +0.30;
    # beyond three previous live births, add about +0.06 per birth, capped.
    ramp("PRIORLIVE", 0.10, 0.85, 0.30 / 0.75, direction=-1.0)
    ramp("PRIORLIVE", 1.40, 5.15, 0.06 / 0.75)

    # Prior deaths: interpret the rare-history anchors -0.08 and 5.82 as
    # approximately zero and one. The first death adds +0.85, with smaller
    # increments for further deaths, capped at a total contribution of 1.35.
    ramp("PRIORDEAD", -0.08, 5.82, 0.85 / 5.90)
    ramp("PRIORDEAD", 5.82, 17.62, 0.25 / 5.90)

    # Other terminations combine heterogeneous histories, so use a weaker,
    # diminishing contribution without assuming an exact raw count scale.
    ramp("PRIORTERM", -0.48, 1.70, 0.14)
    ramp("PRIORTERM", 1.70, 4.96, 0.075)

    # The standardized binary anchors recover approximate presence. This
    # avoids treating a one-SD change as a complete absent-to-present change.
    # These dominant contributions correspond roughly to risk multipliers
    # of three for diabetes and four for hypertension on a log-risk scale.
    ramp("RF_PDIAB", -0.11, 9.37, 1.05 / 9.48)
    ramp("RF_PHYPE", -0.17, 5.80, 1.35 / 5.97)

    # Missingness replaces the field's measured contribution. These small
    # hand-chosen defaults reflect uncertainty relative to the lowest-risk
    # reference, without treating an unknown diagnosis as a present one.
    missing_defaults = {
        "BMI": 0.12,
        "PRIORLIVE": 0.12,
        "PRIORDEAD": 0.015,
        "PRIORTERM": 0.05,
        "RF_PDIAB": 0.02,
        "RF_PHYPE": 0.06,
    }
    for name, contribution in missing_defaults.items():
        W0[positive, idx["missing__" + name]] = contribution

    W1 = np.stack(rows)
    b1 = np.asarray(biases, dtype=np.float64)
    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[positive] = np.asarray(output_weights, dtype=np.float64)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
