"""Manually specified clinical risk scores; no learned parameters or file I/O."""

import numpy as np


# These ten clinical hypotheses were specified before any dev evaluation.
# Multipliers express relative emphasis, not coefficients estimated from data.
PROFILE = "central_adiposity"
PROFILES = {
    "balanced": {},
    "metabolic": {
        "BMI": 1.4, "waist_circumference": 1.2, "diabetes": 1.2,
        "HbA1c": 1.15, "AST": 0.8, "ALT": 1.2, "platelets": 0.7,
        "albumin": 0.8, "age": 0.7,
    },
    "injury": {"AST": 1.35, "ALT": 1.5, "GGT": 1.25, "ratio": 0.7},
    "fibrosis": {
        "age": 2.0, "platelets": 1.6, "albumin": 1.4,
        "ratio": 1.5, "AST": 1.1, "ALT": -0.5,
    },
    "central_adiposity": {"BMI": 0.65, "waist_circumference": 2.4},
    "no_age": {"age": 0.0},
    "core_signals": {"auxiliary": 0.0, "age": 0.5, "ratio": 0.0},
    "metabolic_injury": {
        "BMI": 1.4, "waist_circumference": 1.2, "diabetes": 1.2,
        "HbA1c": 1.15, "age": 0.5, "AST": 1.3, "ALT": 1.6,
        "GGT": 1.25, "platelets": 0.7, "albumin": 0.8,
        "ratio": 0.5, "auxiliary": 0.5,
    },
    "adiposity_injury": {
        "BMI": 1.7, "waist_circumference": 0.5, "diabetes": 1.5,
        "age": 0.0, "ALT": 2.0, "platelets": 0.4,
        "albumin": 0.8, "ratio": 0.0, "auxiliary": 0.3,
    },
    "ast_fibrosis": {
        "AST": 1.5, "ALT": -0.7, "BMI": 1.3, "diabetes": 1.2,
        "platelets": 1.2, "albumin": 1.2, "ratio": 0.0, "age": 0.5,
    },
}


def build(features, classes):
    """Return a bounded, piecewise-linear clinical score in the required form."""
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("lsm_8_or_more")
    n = len(features)
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    bias[positive] = -3.4
    rows, offsets, outputs = [], [], []
    emphasis = PROFILES[PROFILE]

    def hinge(direction, threshold, coefficient):
        if coefficient == 0:
            return
        row = np.zeros(n, dtype=np.float64)
        for name, multiplier in direction.items():
            row[idx[name]] = multiplier
        rows.append(row)
        offsets.append(-float(threshold))
        outputs.append(float(coefficient))

    def curve(name, knots, values, reference, auxiliary=False):
        """Interpolate hand-written points, with constant tails at both ends."""
        scale = emphasis.get(name, 1.0)
        if auxiliary:
            scale *= emphasis.get("auxiliary", 1.0)
        values = np.asarray(values, dtype=np.float64) * scale
        slopes = np.diff(values) / np.diff(knots)
        changes = np.diff(np.concatenate(([0.0], slopes, [0.0])))
        for knot, change in zip(knots, changes):
            hinge({name: 1.0}, knot, change)
        # Center each curve at a healthy/reference value. Optional measurements
        # use their imputation value as reference, so missingness is neutral.
        bias[positive] += values[0] - np.interp(reference, knots, values)

    w0[positive, idx["male"]] = 0.25
    w0[positive, idx["told_diabetes"]] = 0.65 * emphasis.get("diabetes", 1.0)
    w0[positive, idx["told_borderline_diabetes"]] = 0.20 * emphasis.get("diabetes", 1.0)

    # Metabolic disease: bounded contributions avoid extrapolating rare extremes.
    curve("age", [18, 45, 65, 80], [-0.30, 0.0, 0.20, 0.20], 45)
    curve("BMI", [18, 23, 30, 40, 55], [-0.35, 0.0, 0.70, 1.65, 2.25], 24)
    curve("waist_circumference", [65, 85, 105, 130, 155],
          [-0.30, 0.0, 0.35, 0.65, 0.75], 88)
    curve("HbA1c", [5.5, 6.5, 8.0, 11.0], [0.0, 0.23, 0.50, 0.65], 5.4)

    # Injury/cholestasis: diminishing returns approximate logarithmic effects.
    curve("AST", [10, 20, 35, 60, 100, 200],
          [-0.45, -0.15, 0.40, 0.95, 1.45, 2.00], 25)
    curve("ALT", [10, 20, 40, 80, 160], [-0.18, -0.06, 0.17, 0.37, 0.50], 25)
    curve("GGT", [10, 25, 50, 100, 200, 400], [-0.25, 0.0, 0.30, 0.60, 0.90, 1.05], 25)

    # Portal hypertension and impaired synthesis; mild abnormalities have less
    # influence than pronounced thrombocytopenia or hypoalbuminemia.
    curve("platelets", [50, 100, 150, 200, 300, 450],
          [1.90, 1.30, 0.65, 0.22, -0.12, -0.12], 250)
    curve("albumin", [2.5, 3.5, 4.2, 4.8], [1.40, 0.60, 0.0, -0.18], 4.2)

    # Small supporting contributions, each capped because none is specific.
    curve("ALP", [70, 120, 250], [0.0, 0.12, 0.30], 70, auxiliary=True)
    curve("globulin", [2.5, 3.0, 4.0, 5.0], [-0.05, 0.05, 0.30, 0.40], 2.8, auxiliary=True)
    curve("RDW", [13, 15, 18], [0.0, 0.20, 0.35], 13, auxiliary=True)
    curve("MCV", [94, 104, 114], [0.0, 0.15, 0.25], 90, auxiliary=True)
    curve("total_bilirubin", [1.2, 2.0, 4.0], [0.0, 0.10, 0.35], 0.6, auxiliary=True)

    # A bounded AST-predominance term; this is not an exact AST/ALT ratio.
    ratio_weight = 0.012 * emphasis.get("ratio", 1.0)
    hinge({"AST": 1.0, "ALT": -0.8}, 10, ratio_weight)
    hinge({"AST": 1.0, "ALT": -0.8}, 70, -ratio_weight)

    w1 = np.asarray(rows, dtype=np.float64)
    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[positive] = outputs
    return {"W0": w0, "b": bias, "W1": w1,
            "b1": np.asarray(offsets, dtype=np.float64), "W2": w2}
