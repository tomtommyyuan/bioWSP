"""Hand-specified five-year mortality ranking; no estimation or data access."""

import numpy as np


def build(features, classes):
    """Return an additive clinical/molecular score encoded as a small ReLU net."""
    idx = {name: i for i, name in enumerate(features)}
    alive = classes.index("alive_at_5y")
    died = classes.index("died_within_5y")
    if len(idx) != 25 or len(features) != 25 or len(classes) != 2:
        raise ValueError("Expected the specified 25 features and two classes")

    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    # Only a reference offset; this is not a calibrated probability model.
    bias[died] = np.log(254.0 / 875.0)
    hidden_rows, hidden_biases, hidden_effects = [], [], []

    def linear(name, effect):
        w0[died, idx[name]] += effect

    def hinge(name, threshold, effect, direction=1.0):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[name]] = direction
        hidden_rows.append(row)
        hidden_biases.append(-direction * threshold)
        hidden_effects.append(effect)

    def bounded_linear(name, effect, lower=-2.5, upper=2.5):
        # effect * clip(x, lower, upper), represented exactly with two hinges.
        linear(name, effect)
        hinge(name, lower, effect, direction=-1.0)
        hinge(name, upper, -effect)

    # All-cause mortality rises faster at older ages. Thresholds are in the
    # supplied standardized units; no unreported raw means/SDs are assumed.
    linear("age_years", 0.28)
    hinge("age_years", -1.50, 0.28, direction=-1.0)
    hinge("age_years", 0.25, 0.38)
    hinge("age_years", 1.10, 0.30)

    # Size remains adverse, with diminishing increments for very large tumours.
    linear("tumor_size_mm", 0.48)
    hinge("tumor_size_mm", -1.50, 0.48, direction=-1.0)
    hinge("tumor_size_mm", 1.25, -0.23)
    hinge("tumor_size_mm", 3.00, -0.13)

    # The supplied lower endpoint/median (-0.48) identifies node-negative
    # disease approximately. A short ramp captures the first involved nodes,
    # followed by a continuous, increasing curve with diminishing slope.
    node_terms = ((-0.48, 2.55), (-0.28, -1.50), (0.35, -0.50), (1.50, -0.30))
    for threshold, effect in node_terms:
        hinge("positive_nodes", threshold, effect)
    # Center the nodal contribution at standardized zero, like linear terms.
    bias[died] -= sum(effect * max(-threshold, 0.0)
                      for threshold, effect in node_terms)

    linear("histologic_grade", 0.22)
    linear("er_positive", -0.12)
    linear("pr_positive", -0.11)
    linear("her2_positive", 0.12)

    # These are modest, complementary contributions, not independent full
    # hazard-ratio estimates. Shared biology is deliberately downweighted.
    expression_effects = {
        "expr_MKI67": 0.065,
        "expr_AURKA": 0.085,
        "expr_BIRC5": 0.055,
        "expr_CCNB1": 0.055,
        "expr_MYBL2": 0.040,
        "expr_ESR1": -0.050,
        "expr_PGR": -0.025,
        "expr_ERBB2": 0.035,
        "expr_GRB7": 0.045,
        "expr_BCL2": -0.060,
        "expr_SCUBE2": -0.035,
        "expr_BAG1": -0.035,
        "expr_MMP11": 0.070,
        "expr_CD68": 0.015,
        "expr_GSTM1": -0.010,
    }
    for name, effect in expression_effects.items():
        bounded_linear(name, effect)

    # Correct known median imputations without claiming that missingness is
    # intrinsically prognostic. Unknown nodal status gets a modest intermediate
    # burden; unknown size and grade get the standardized-zero contribution.
    linear("missing__tumor_size_mm", 0.48 * 0.24)
    linear("missing__positive_nodes", 0.42)
    linear("missing__histologic_grade", -0.22 * 0.86)

    w1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    w2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    w2[died] = np.asarray(hidden_effects, dtype=np.float64)
    # The alive logit is zero; death minus alive is the complete risk score.
    assert np.all(w0[alive] == 0.0) and len(hidden_rows) <= 64
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
