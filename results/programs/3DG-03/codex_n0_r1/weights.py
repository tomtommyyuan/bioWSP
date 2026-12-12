"""Hand-set priors for monocyte promoter-capture Hi-C detection.

No data, fitting, randomness, file access, or process/network operations are
used by build(). All parameters below are fixed biological heuristics.
"""

import numpy as np


# (feature, score coefficient, lower saturation point, upper saturation point)
# Saturation points are in the supplied standardized feature units. Coverage
# and signal describe related evidence, so coverage gets substantially less
# weight. The two nearly redundant acetylated-coverage features share a budget.
_MARK_TERMS = (
    ("other_end_enhancer_fraction", 0.16, -1.00, 2.00),
    ("other_end_h3k4me1_fraction", 0.06, -2.00, 1.00),
    ("other_end_h3k27ac_fraction", 0.04, -1.00, 2.00),
    ("other_end_h3k4me1_signal", 0.16, -2.50, 2.00),
    ("other_end_h3k27ac_signal", 0.40, -2.00, 2.50),
    ("bait_h3k4me1_fraction", 0.04, -1.25, 2.00),
    ("bait_h3k27ac_fraction", 0.10, -0.75, 2.00),
    ("bait_h3k4me1_signal", 0.08, -2.50, 2.50),
    ("bait_h3k27ac_signal", 0.28, -2.50, 2.50),
)


def build(features, classes):
    """Return the specified two-logit network, with 20 fixed ReLU units."""
    expected_features = {
        "log10_distance",
        "bait_h3k4me1_present",
        "bait_h3k27ac_present",
        *(term[0] for term in _MARK_TERMS),
    }
    if len(features) != 12 or set(features) != expected_features:
        raise ValueError("Expected exactly the twelve task features.")
    if len(classes) != 2 or set(classes) != {"not_detected", "detected"}:
        raise ValueError("Expected the two task classes.")

    idx = {name: i for i, name in enumerate(features)}
    positive = list(classes).index("detected")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    hidden_rows = []
    hidden_biases = []
    hidden_coefficients = []

    def hinge(feature, slope, offset, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[feature]] = slope
        hidden_rows.append(row)
        hidden_biases.append(offset)
        hidden_coefficients.append(coefficient)

    # An uncalibrated decision threshold; this constant cannot change ranking.
    bias[positive] = -4.00

    # Contact opportunity and detection power generally decline with distance.
    # Keep that prior dominant, but soften the extrapolation in either tail.
    # Distance slopes: -1.00 below -1.5, -1.35 in the middle, -1.15 above 0.5.
    w0[positive, idx["log10_distance"]] = -1.35
    hinge("log10_distance", -1.00, -1.50, -0.35)
    hinge("log10_distance", 1.00, -0.50, 0.20)

    for feature, coefficient, lower, upper in _MARK_TERMS:
        # clip(z, lower, upper) = z + relu(lower-z) - relu(z-upper).
        # In particular, an imputed zero signal contributes exactly zero.
        w0[positive, idx[feature]] = coefficient
        hinge(feature, -1.00, lower, coefficient)
        hinge(feature, 1.00, -upper, -coefficient)

    # These distinguish an absent peak from a present peak of mean strength.
    # Acetylation is a more direct activity indicator than promoter H3K4me1.
    w0[positive, idx["bait_h3k4me1_present"]] = 0.06
    w0[positive, idx["bait_h3k27ac_present"]] = 0.35

    w2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    w2[positive] = np.asarray(hidden_coefficients, dtype=np.float64)
    return {
        "W0": w0,
        "b": bias,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": w2,
    }
