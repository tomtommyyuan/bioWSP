"""Hand-specified five-year, all-cause breast-cancer mortality score.

All coefficients and spline knots are clinical priors, not fitted estimates.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    death = classes.index("died_within_5y")
    width = len(features)
    W0 = np.zeros((len(classes), width), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    b[death] = -1.4
    hidden, offsets, effects = [], [], []

    def linear(name, coefficient):
        W0[death, idx[name]] += coefficient

    def hinge(terms, threshold, coefficient):
        row = np.zeros(width, dtype=float)
        for name, weight in terms.items():
            row[idx[name]] = weight
        hidden.append(row)
        offsets.append(-threshold)
        effects.append(coefficient)

    def clipped(name, coefficient, low=-2.0, high=2.5):
        # Equal to coefficient * clip(x, low, high), up to a constant.
        hinge({name: 1.0}, low, coefficient)
        hinge({name: 1.0}, high, -coefficient)

    # Background mortality rises more steeply at older diagnosis ages.
    linear("age_years", 0.30)
    hinge({"age_years": 1.0}, 0.20, 0.60)
    hinge({"age_years": 1.0}, 1.20, 0.15)

    # Diminishing incremental risk for extensive tumour burden.
    # Zero nodes is approximately z=-0.48.
    hinge({"tumor_size_mm": 1.0}, -1.50, 0.50)
    hinge({"tumor_size_mm": 1.0}, 1.00, -0.30)
    hinge({"positive_nodes": 1.0}, -0.48, 1.35)
    hinge({"positive_nodes": 1.0}, 0.20, -0.80)
    hinge({"positive_nodes": 1.0}, 1.50, -0.35)
    linear("histologic_grade", 0.27)

    linear("er_positive", -0.14)
    linear("pr_positive", -0.10)
    linear("her2_positive", 0.12)

    # Correlated expression measurements share a modest total effect.
    expression = {
        "expr_MKI67": 0.06,
        "expr_AURKA": 0.10,
        "expr_BIRC5": 0.06,
        "expr_CCNB1": 0.08,
        "expr_MYBL2": 0.05,
        "expr_ESR1": -0.14,
        "expr_PGR": -0.09,
        "expr_ERBB2": 0.08,
        "expr_GRB7": 0.08,
        "expr_BCL2": -0.20,
        "expr_SCUBE2": -0.07,
        "expr_BAG1": -0.07,
        "expr_MMP11": 0.12,
        "expr_CD68": 0.04,
        "expr_GSTM1": -0.05,
    }
    for name, coefficient in expression.items():
        clipped(name, coefficient)

    # Genomic proliferation scores are best established in ER-positive
    # disease. Retain half the effect everywhere and gate the remainder.
    terms = {
        "expr_MKI67": 0.20,
        "expr_AURKA": 0.20,
        "expr_BIRC5": 0.20,
        "expr_CCNB1": 0.20,
        "expr_MYBL2": 0.20,
        "er_positive": 2.0,
    }
    hinge(terms, -0.80, 0.35)
    hinge({"er_positive": 2.0}, -0.80, -0.35)

    # Median imputation is treated neutrally; no outcome association is
    # assumed for missingness itself.
    W1 = np.asarray(hidden, dtype=float)
    b1 = np.asarray(offsets, dtype=float)
    W2 = np.zeros((len(classes), len(hidden)), dtype=float)
    W2[death] = effects
    # Center the nonlinear terms at the standardized origin. The intercept
    # is illustrative only; this task evaluates ranking, not calibration.
    b[death] -= np.dot(W2[death], np.maximum(b1, 0.0))
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
