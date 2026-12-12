"""Hand-written nuclear morphology score; no learned parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros(len(features), dtype=float)
    intercept = 0.0

    # The reference values describe an intermediate morphology, not fitted
    # class means. Correlated measurements share a single evidence budget.
    terms = [
        ("radius_worst", 0.60, 16.5),
        ("radius_mean", 0.15, 14.5),
        ("concave_points_worst", 22.0, 0.13),
        ("concave_points_mean", 12.0, 0.06),
        ("concavity_worst", 1.5, 0.30),
        ("texture_worst", 0.10, 26.0),
        ("texture_mean", 0.04, 20.0),
        ("radius_se", 2.0, 0.45),
        ("smoothness_worst", 4.0, 0.14),
        ("symmetry_worst", 1.5, 0.30),
    ]
    for name, slope, reference in terms:
        w[idx[name]] += slope
        intercept -= slope * reference

    W0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    malignant = classes.index("malignant")
    W0[malignant] = w
    b[malignant] = intercept
    return {"W0": W0, "b": b}
