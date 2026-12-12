"""Hand-written, saturating expression-breadth model; no fitted parameters."""

import numpy as np


def build(features, classes):
    """Return weights for score = 1 + sum_j a_j * min(x_j, -0.5).

    Brain tissues share 40% of the weight; other tissues share 60%.
    Capping each contribution rewards breadth without letting one unusually
    highly expressed tissue dominate. All constants were chosen by hand.
    """
    n = len(features)
    if n != 54 or len(set(features)) != 54:
        raise ValueError("Expected 54 distinct expression features")
    if len(classes) != 2 or set(classes) != {
        "dosage_sensitivity_unlikely", "haploinsufficient"
    }:
        raise ValueError("Unexpected class names")

    neural_indices = [i for i, name in enumerate(features)
                      if name.startswith("log1p_tpm_brain_")]
    other_indices = [i for i, name in enumerate(features)
                     if not name.startswith("log1p_tpm_brain_")]
    if len(neural_indices) != 13 or len(other_indices) != 41:
        raise ValueError("Expected 13 brain tissues and 41 other tissues")

    brain = np.zeros(n, dtype=np.float64)
    peripheral = np.zeros(n, dtype=np.float64)
    brain[neural_indices] = 1.0 / len(neural_indices)
    peripheral[other_indices] = 1.0 / len(other_indices)
    a = 0.60 * peripheral + 0.40 * brain

    hi = classes.index("haploinsufficient")
    low = classes.index("dosage_sensitivity_unlikely")
    W0 = np.zeros((2, n), dtype=np.float64)
    W0[hi] = a / 2.0
    W0[low] = -a / 2.0
    b = np.zeros(2, dtype=np.float64)
    b[hi], b[low] = 0.50, -0.50

    # x - relu(x + 0.5) = min(x, -0.5), using 54 hidden units.
    return {
        "W0": W0,
        "b": b,
        "W1": np.eye(n, dtype=np.float64),
        "b1": np.full(n, 0.50, dtype=np.float64),
        "W2": -W0,
    }
