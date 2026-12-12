"""Hand-specified prognostic score; no data access or parameter fitting."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {"alive_at_5y", "died_within_5y"}:
        raise ValueError("Unexpected outcome classes")

    linear = np.zeros(len(features), dtype=np.float64)
    hidden_rows, hidden_biases, hidden_weights = [], [], []
    # A reference offset only: probabilities are not calibrated by this model.
    intercept = -1.24

    def add_linear(name, weight):
        linear[idx[name]] += weight

    def hinge(terms, threshold, weight):
        """Add weight * relu(sum(terms[name] * x[name]) - threshold)."""
        nonlocal intercept
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(-threshold)
        hidden_weights.append(weight)
        # Center each contribution at standardized measurements equal to zero.
        intercept -= weight * max(-threshold, 0.0)

    def piecewise(name, knots, slopes):
        """Continuous increasing curve, flat below its first knot."""
        previous_slope = 0.0
        for knot, slope in zip(knots, slopes):
            hinge({name: 1.0}, knot, slope - previous_slope)
            previous_slope = slope

    def bounded_group(terms, weight, lower, upper):
        # Centered clipped group value, represented exactly with two ReLUs.
        hinge(terms, lower, weight)
        hinge(terms, upper, -weight)

    # All-cause mortality: a broad middle-age plateau, a small very-young
    # penalty, and increasingly steep contributions at older ages.
    add_linear("age_years", 0.20)
    hinge({"age_years": -1.0}, 0.90, 0.20)
    hinge({"age_years": -1.0}, 1.80, 0.12)
    hinge({"age_years": 1.0}, 0.25, 0.30)
    hinge({"age_years": 1.0}, 1.00, 0.30)
    hinge({"age_years": 1.0}, 1.75, 0.20)

    # Size and nodal burden have diminishing marginal effects. The supplied
    # -0.48 node floor denotes zero involved nodes. Other knots are deliberately
    # approximate choices on the standardized scale, not inferred raw cutoffs.
    piecewise("tumor_size_mm",
              (-1.35, -0.65, 0.50, 2.00, 4.00),
              (0.70, 0.50, 0.27, 0.12, 0.05))
    piecewise("positive_nodes",
              (-0.48, -0.26, 0.19, 1.30, 3.08, 6.19),
              (1.90, 1.00, 0.50, 0.25, 0.12, 0.06))
    bounded_group({"histologic_grade": 1.0}, 0.29, -2.27, 0.86)

    # Clinical receptor coefficients are modest because expression supplies
    # related information. These inputs are already standardized, not raw 0/1.
    add_linear("er_positive", -0.10)
    add_linear("pr_positive", -0.07)
    add_linear("her2_positive", 0.09)

    # Correlated proliferation measurements share a single effect budget.
    bounded_group({
        "expr_MKI67": 0.18,
        "expr_AURKA": 0.24,
        "expr_BIRC5": 0.20,
        "expr_CCNB1": 0.22,
        "expr_MYBL2": 0.16,
    }, 0.36, -1.50, 2.00)

    # Endocrine differentiation and anti-apoptotic BCL2 expression usually
    # mark more favorable breast-cancer biology in this prognostic setting.
    bounded_group({
        "expr_ESR1": 0.27,
        "expr_PGR": 0.27,
        "expr_BCL2": 0.30,
        "expr_SCUBE2": 0.16,
    }, -0.22, -1.80, 1.50)
    bounded_group({"expr_ERBB2": 0.50, "expr_GRB7": 0.50},
                  0.07, -1.50, 2.50)

    # Smaller secondary signals: stromal invasion, macrophages, and favorable
    # differentiation/detoxification markers. Bound individual extreme values.
    bounded_group({"expr_MMP11": 1.0}, 0.075, -2.00, 2.50)
    bounded_group({"expr_CD68": 1.0}, 0.025, -2.00, 2.50)
    bounded_group({"expr_BAG1": 1.0}, -0.035, -2.00, 2.50)
    bounded_group({"expr_GSTM1": 1.0}, -0.015, -2.00, 2.50)

    # Missing nodes were imputed as node-negative: assign modest uncertainty
    # instead of assuming that absence of measurement establishes zero burden.
    # Missing grade was imputed as grade 3 (+0.86); replace its contribution
    # with that of the training mean (zero). Median size is a reasonable default.
    add_linear("missing__positive_nodes", 0.35)
    add_linear("missing__histologic_grade", -0.29 * 0.86)
    add_linear("missing__tumor_size_mm", 0.0)

    death = classes.index("died_within_5y")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    w1 = np.asarray(hidden_rows, dtype=np.float64)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    w2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    w0[death] = linear
    b[death] = intercept
    w2[death] = hidden_weights
    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
