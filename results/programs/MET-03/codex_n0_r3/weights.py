"""Hand-specified acute-exercise score; no data access or parameter fitting."""

import numpy as np


# (feature, signed importance, lower bound, upper bound).
# Inputs already have the pooled log-concentration standardization described
# in TASK.md. These are expert choices in those units, not fitted estimates.
# Bounds stop an unusually high/low baseline or assay value dominating the
# combined evidence. Unlisted metabolites have exactly zero weight.
_MARKERS = (
    # Rapid glycolytic response and its lactoyl-amino-acid product.
    ("Lactic_acid", 3.40, -1.10, 1.10),
    ("Lactoyl_Phenylalanine", 2.50, -1.40, 1.50),
    # ATP degradation; hypoxanthine receives most of this family's weight.
    ("Hypoxanthine", 1.25, -1.50, 1.80),
    ("Xanthine", 0.45, -1.50, 1.80),
    ("Inosine", 0.30, -1.50, 1.80),
    # Glycolysis, muscle succinate release, and acetyl-group buffering.
    ("Pyruvic_acid", 0.90, -1.50, 1.50),
    ("Succinic_acid", 0.85, -1.50, 1.80),
    ("CAR_2:0", 0.70, -1.50, 2.00),
    # Smaller, correlated or less immediate supporting responses.
    ("Malic_acid", 0.35, -1.20, 2.00),
    ("alpha-Ketoglutaric_acid", 0.20, -1.50, 1.80),
    ("Fumaric_acid", 0.15, -1.50, 1.80),
    ("Citric_acid", 0.12, -1.50, 1.50),
    ("CAR_3:0", 0.12, -1.50, 1.80),
    # Weak glucose-alanine-cycle / muscle amino-nitrogen evidence.
    ("Alanine", 0.20, -1.50, 1.50),
    ("Glutamate", -0.12, -1.50, 1.50),
)


def build(features, classes):
    """Return numpy parameters for a bounded additive score in class order.

    score = sum(weight * clip(x[feature], lower, upper))

    Each clip uses the identity
        clip(z, lo, hi) = z - relu(z - hi) + relu(lo - z).
    Thus the specified skip connection and 30 ReLU units represent the score
    exactly. Opposite half-scores are assigned to the two class logits.
    """
    if len(features) != 165 or len(set(features)) != len(features):
        raise ValueError("Expected 165 distinct metabolite features")
    if len(classes) != 2 or set(classes) != {
        "before_exercise", "after_exercise"
    }:
        raise ValueError("Expected before_exercise and after_exercise classes")

    idx = {name: j for j, name in enumerate(features)}
    class_idx = {name: j for j, name in enumerate(classes)}
    before = class_idx["before_exercise"]
    after = class_idx["after_exercise"]
    hidden = 2 * len(_MARKERS)

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((2, hidden), dtype=np.float64)

    for marker_number, (name, weight, lower, upper) in enumerate(_MARKERS):
        j = idx[name]
        upper_unit = 2 * marker_number
        lower_unit = upper_unit + 1

        W0[after, j] = weight / 2.0
        W0[before, j] = -weight / 2.0

        W1[upper_unit, j] = 1.0
        b1[upper_unit] = -upper
        W1[lower_unit, j] = -1.0
        b1[lower_unit] = lower

        W2[after, upper_unit] = -weight / 2.0
        W2[after, lower_unit] = weight / 2.0
        W2[before, upper_unit] = weight / 2.0
        W2[before, lower_unit] = -weight / 2.0

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
