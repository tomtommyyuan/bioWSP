import numpy as np


def build(features, classes):
    """Build a deterministic, hand-specified gait score without fitting data.

    Each selected standardized feature contributes a weighted soft-clipped
    value. Slopes outside [-2, 2] are one fifth of the central slope, so an
    extreme measurement supplies diminishing evidence while preserving order.
    """
    if len(classes) != 2 or set(classes) != {"control", "parkinsons"}:
        raise ValueError("Expected the classes control and parkinsons")
    if len(features) != 14 or len(set(features)) != 14:
        raise ValueError("Expected 14 distinct gait features")

    idx = {name: i for i, name in enumerate(features)}
    # Coefficients describe the patient-minus-control score per standard
    # deviation in the central range. Both feet use the same coefficients.
    terms = [
        ("left_stride_cv", 0.65),
        ("right_stride_cv", 0.65),
        ("left_stance_fraction", 0.40),
        ("right_stance_fraction", 0.40),
        ("left_normalized_force_p95", -0.10),
        ("right_normalized_force_p95", -0.10),
        ("stride_time_asymmetry", 0.15),
        ("stance_fraction_asymmetry", 0.20),
    ]

    direction = np.zeros(2, dtype=np.float64)
    direction[classes.index("control")] = -0.5
    direction[classes.index("parkinsons")] = 0.5

    hidden_size = 2 * len(terms)
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    W1 = np.zeros((hidden_size, len(features)), dtype=np.float64)
    b1 = np.full(hidden_size, -2.0, dtype=np.float64)
    W2 = np.zeros((2, hidden_size), dtype=np.float64)

    for term, (name, coefficient) in enumerate(terms):
        column = idx[name]
        upper, lower = 2 * term, 2 * term + 1
        W0[:, column] = direction * coefficient
        W1[upper, column] = 1.0
        W1[lower, column] = -1.0
        # g(z) = z - 0.8 relu(z - 2) + 0.8 relu(-z - 2).
        W2[:, upper] = direction * (-0.8 * coefficient)
        W2[:, lower] = direction * (0.8 * coefficient)

    # The only prior comes from the class counts explicitly given in TASK.md.
    # It affects score > 0 decisions, but cannot affect AUROC.
    b = direction * np.log(58.0 / 41.0)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
