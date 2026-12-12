"""Hand-specified breast-cancer five-year all-cause mortality ranking.

All coefficients are fixed clinical/biological judgments. There is no training,
file access, random sampling, or cohort-specific estimation in build().
"""

import numpy as np


def build(features, classes):
    """Return an additive piecewise-linear model in the requested architecture."""
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {"alive_at_5y", "died_within_5y"}:
        raise ValueError("Expected the two five-year survival classes")

    linear = np.zeros(len(features), dtype=np.float64)
    hidden_rows = []
    hidden_biases = []
    hidden_weights = []

    # Only a convenient score origin: these are not calibrated probabilities.
    intercept = float(np.log(254.0 / 875.0))

    def hinge(name, threshold, coefficient, direction=1.0):
        # coefficient * relu(direction * (x[name] - threshold))
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[name]] = direction
        hidden_rows.append(row)
        hidden_biases.append(-direction * threshold)
        hidden_weights.append(coefficient)

    def clipped_linear(name, coefficient, lower, upper):
        # coefficient * clip(x[name], lower, upper), exactly, using two ReLUs.
        linear[idx[name]] += coefficient
        hinge(name, lower, coefficient, direction=-1.0)
        hinge(name, upper, -coefficient)

    # All-cause mortality rises more steeply in the older part of the cohort.
    # The small young-age term softens the benefit at very young ages, when
    # breast-cancer prognosis can be worse even after measured tumour factors.
    linear[idx["age_years"]] = 0.22
    hinge("age_years", 0.20, 0.24)
    hinge("age_years", 0.90, 0.32)
    hinge("age_years", 1.50, 0.25)
    hinge("age_years", -1.50, 0.10, direction=-1.0)

    # Increasing size matters throughout the usual range, with smaller
    # additional effects for very large tumours. Values below the plausible
    # lower tail or above an extreme upper tail do not extrapolate indefinitely.
    linear[idx["tumor_size_mm"]] = 0.50
    hinge("tumor_size_mm", -1.40, 0.50, direction=-1.0)
    hinge("tumor_size_mm", 0.50, -0.28)
    hinge("tumor_size_mm", 2.00, -0.10)
    hinge("tumor_size_mm", 6.00, -0.12)

    # A concave node-burden curve: the first involved nodes matter most.
    # -0.48 is the supplied standardized node-negative/median value.
    # All other knots and slopes are hand-chosen on the standardized scale;
    # they do not claim an unavailable conversion to exact raw node counts.
    node_knots = (-0.48, -0.15, 0.50, 1.50, 3.00, 5.00, 8.00)
    node_slopes = (1.35, 0.65, 0.30, 0.18, 0.10, 0.05, 0.00)
    previous_slope = 0.0
    node_at_zero = 0.0
    for knot, slope in zip(node_knots, node_slopes):
        change = slope - previous_slope
        hinge("positive_nodes", knot, change)
        node_at_zero += change * max(-knot, 0.0)
        previous_slope = slope
    intercept -= node_at_zero

    # Grade and expression share information, so grade and individual genes
    # receive modest weights rather than independently full-sized effects.
    clipped_linear("histologic_grade", 0.20, -2.27, 0.86)
    linear[idx["er_positive"]] = -0.12
    linear[idx["pr_positive"]] = -0.10
    linear[idx["her2_positive"]] = 0.09

    expression_weights = {
        # Correlated proliferation genes: total weight 0.40 per shared SD.
        "expr_MKI67": 0.070,
        "expr_AURKA": 0.105,
        "expr_BIRC5": 0.085,
        "expr_CCNB1": 0.080,
        "expr_MYBL2": 0.060,
        # Endocrine differentiation and more favorable tumour biology.
        "expr_ESR1": -0.050,
        "expr_PGR": -0.035,
        "expr_BCL2": -0.060,
        "expr_SCUBE2": -0.035,
        "expr_BAG1": -0.030,
        # HER2 signaling complements, but does not replace, measured status.
        "expr_ERBB2": 0.045,
        "expr_GRB7": 0.060,
        # Small effects for stromal/invasive and other weaker signals.
        "expr_MMP11": 0.075,
        "expr_CD68": 0.020,
        "expr_GSTM1": -0.020,
    }
    for name, coefficient in expression_weights.items():
        clipped_linear(name, coefficient, -2.50, 2.50)

    # When a value is missing, replace its median-imputed score contribution
    # with that at x=0 (the standardized mean). These are exact corrections at
    # the task's stated, rounded medians, not fitted missingness associations.
    linear[idx["missing__tumor_size_mm"]] = 0.50 * 0.24
    linear[idx["missing__positive_nodes"]] = node_at_zero
    linear[idx["missing__histologic_grade"]] = -0.20 * 0.86

    # Symmetric logits make their difference exactly the hand-specified score.
    death = classes.index("died_within_5y")
    alive = classes.index("alive_at_5y")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((2, len(hidden_weights)), dtype=np.float64)
    coefficients = np.asarray(hidden_weights, dtype=np.float64)
    W0[death], W0[alive] = 0.5 * linear, -0.5 * linear
    b[death], b[alive] = 0.5 * intercept, -0.5 * intercept
    W2[death], W2[alive] = 0.5 * coefficients, -0.5 * coefficients
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
