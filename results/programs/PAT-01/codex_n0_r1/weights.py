"""Hand-specified nuclear morphology score; no training or data access."""

import numpy as np


# name, center, scale, importance, lower knot, upper knot, lower/upper slopes
# Centers are the training medians supplied in TASK.md. Scales, importance,
# and knots are manually chosen, in the source's numerical units. Knots act
# on z = (x - center) / scale; all tail slopes remain positive.
# These constants were fixed without fitting or evaluation on records.
_TERMS = (
    ("radius_worst", 14.98, 5.0, 2.40, -1.0, 2.0, 0.50, 0.70),
    ("radius_mean", 13.38, 4.0, 0.40, -1.0, 2.0, 0.50, 0.70),
    ("concave_points_worst", 0.09975, 0.060, 2.10, -1.5, 1.5, 0.25, 0.25),
    ("concave_points_mean", 0.03515, 0.040, 0.80, -0.8, 1.5, 0.25, 0.25),
    ("concavity_mean", 0.06181, 0.100, 0.25, -0.6, 1.5, 0.25, 0.15),
    ("concavity_worst", 0.221, 0.250, 0.15, -0.8, 1.5, 0.25, 0.15),
    ("texture_mean", 18.9, 5.0, 0.65, -1.6, 2.0, 0.35, 0.35),
    ("texture_worst", 25.47, 7.0, 0.80, -1.5, 1.8, 0.35, 0.35),
    ("radius_se", 0.3331, 0.300, 0.85, -0.8, 1.5, 0.35, 0.25),
    ("smoothness_worst", 0.1324, 0.025, 0.65, -1.5, 1.8, 0.35, 0.25),
)


def build(features, classes):
    """Return the exact requested linear-plus-ReLU model as numpy arrays.

    For each selected feature, let z = (x - center) / scale. The evidence
    transform is z between its knots, with gentler linear tails:

        g(z) = lower_slope*z + (1-lower_slope)*lower
             + (1-lower_slope)*relu(z-lower)
             + (upper_slope-1)*relu(z-upper).

    The malignant-minus-benign score is -1 + sum(importance*g(z)).
    No sigmoid is needed for ranking, and the score is not a probability.
    """
    if len(features) != 30 or len(set(features)) != 30:
        raise ValueError("Expected 30 distinct feature names")
    if len(classes) != 2 or set(classes) != {"benign", "malignant"}:
        raise ValueError("Expected benign and malignant classes")

    idx = {name: i for i, name in enumerate(features)}
    class_idx = {name: i for i, name in enumerate(classes)}
    n_hidden = 2 * len(_TERMS)
    linear = np.zeros(len(features), dtype=np.float64)
    intercept = -1.0
    W1 = np.zeros((n_hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(n_hidden, dtype=np.float64)
    hidden = np.zeros(n_hidden, dtype=np.float64)

    for k, term in enumerate(_TERMS):
        name, center, scale, importance, lower, upper, low_slope, high_slope = term
        j = idx[name]
        linear[j] += importance * low_slope / scale
        intercept += importance * (
            -low_slope * center / scale + (1.0 - low_slope) * lower
        )

        lo, hi = 2 * k, 2 * k + 1
        W1[lo, j] = 1.0 / scale
        W1[hi, j] = 1.0 / scale
        b1[lo] = -center / scale - lower
        b1[hi] = -center / scale - upper
        hidden[lo] = importance * (1.0 - low_slope)
        hidden[hi] = importance * (high_slope - 1.0)

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W2 = np.zeros((2, n_hidden), dtype=np.float64)
    for name, sign in (("benign", -0.5), ("malignant", 0.5)):
        row = class_idx[name]
        W0[row] = sign * linear
        b[row] = sign * intercept
        W2[row] = sign * hidden

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
