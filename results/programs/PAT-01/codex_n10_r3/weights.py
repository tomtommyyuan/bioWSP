"""Hand-written nuclear morphology score; no fitting or data access."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    malignant = classes.index("malignant")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)

    # (feature, coefficient in the source's raw scale, reference value).
    # The reference values set the decision threshold, not the ranking.
    # Radius represents size without separately counting area and perimeter.
    # Concave-points values are treated as fractional contour measurements.
    cues = (
        ("radius_worst", 0.40, 16.0),
        ("concave_points_worst", 16.0, 0.12),
        ("concave_points_mean", 8.0, 0.05),
        ("texture_worst", 0.10, 26.0),
        ("texture_mean", 0.02, 19.0),
        ("smoothness_worst", 8.0, 0.14),
        ("radius_se", 0.80, 0.40),
        ("concavity_worst", 0.60, 0.30),
    )
    for name, coefficient, reference in cues:
        W0[malignant, idx[name]] += coefficient
        b[malignant] -= coefficient * reference
    return {"W0": W0, "b": b}
