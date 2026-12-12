"""Hand-written nuclear-morphology score; no training or data access."""

import numpy as np


# Each term contains:
#   linear combination of inputs, weight per raw unit, center,
#   lower knee, upper knee, lower-tail slope fraction, upper-tail fraction.
# The centers set the decision threshold; they do not change the ranking.
# All values below are hand-selected using morphology and TASK.md's scales.
_TERMS = (
    ({"radius_worst": 1.0},
     0.40, 16.5, 10.0, 24.0, 0.25, 0.25),
    ({"concave_points_worst": 1.0},
     22.0, 0.120, 0.015, 0.200, 0.50, 0.20),
    ({"concave_points_mean": 1.0},
     7.0, 0.050, 0.005, 0.100, 0.50, 0.20),
    ({"texture_mean": 1.0},
     0.10, 20.0, 12.0, 30.0, 0.50, 0.25),
    ({"texture_worst": 1.0},
     0.07, 27.0, 16.0, 40.0, 0.50, 0.25),
    ({"smoothness_worst": 1.0},
     12.0, 0.140, 0.095, 0.180, 0.25, 0.25),
    ({"concavity_mean": 1.0},
     2.0, 0.080, 0.000, 0.180, 0.25, 0.10),
    ({"radius_se": 1.0, "radius_mean": -0.025},
     2.0, 0.050, 0.000, 0.500, 0.25, 0.15),
)


def build(features, classes):
    """Return deterministic numpy weights in the supplied feature/class order."""
    features = list(features)
    classes = list(classes)
    if len(features) != 30 or len(set(features)) != 30:
        raise ValueError("Expected 30 distinct feature names")
    if len(classes) != 2 or set(classes) != {"benign", "malignant"}:
        raise ValueError("Expected benign and malignant classes")

    idx = {name: i for i, name in enumerate(features)}
    malignant = classes.index("malignant")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    hidden_rows = []
    hidden_biases = []
    hidden_weights = []

    for combination, weight, center, low, high, low_tail, high_tail in _TERMS:
        direction = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in combination.items():
            direction[idx[name]] = coefficient

        # For z = direction @ x, start with weight * (z - center).
        W0[malignant] += weight * direction
        b[malignant] -= weight * center

        # Positive lower correction reduces the slope below the lower knee.
        hidden_rows.append(-direction)
        hidden_biases.append(low)
        hidden_weights.append(weight * (1.0 - low_tail))

        # Negative upper correction reduces the slope above the upper knee.
        # Tail slopes remain positive, so evidence never reverses direction.
        hidden_rows.append(direction)
        hidden_biases.append(-high)
        hidden_weights.append(-weight * (1.0 - high_tail))

    W1 = np.asarray(hidden_rows, dtype=np.float64)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    W2[malignant] = np.asarray(hidden_weights, dtype=np.float64)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
