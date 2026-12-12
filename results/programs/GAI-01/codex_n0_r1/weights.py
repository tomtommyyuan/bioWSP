import numpy as np


def build(features, classes):
    """Build a deterministic, hand-specified gait score; no fitting or I/O.

    Positive scores favor Parkinson's disease. Each selected standardized
    feature contributes linearly in its ordinary range, with one fifth of
    that slope in the tails. Left and right feet have identical weights.
    """
    idx = {name: i for i, name in enumerate(features)}
    class_idx = {name: i for i, name in enumerate(classes)}
    if len(idx) != len(features) or len(class_idx) != len(classes):
        raise ValueError("Feature and class names must be unique")
    if len(classes) != 2 or set(classes) != {"control", "parkinsons"}:
        raise ValueError("Expected the control and parkinsons classes")

    # (feature, score coefficient, lower knot, upper knot).
    # These are clinical priors chosen by hand, not estimated from subjects.
    # Rhythm variability receives the most weight, followed by stance time.
    terms = (
        ("left_stride_cv", 0.75, -1.5, 2.5),
        ("right_stride_cv", 0.75, -1.5, 2.5),
        ("left_stance_fraction", 0.45, -1.5, 2.0),
        ("right_stance_fraction", 0.45, -1.5, 2.0),
        ("stride_time_asymmetry", 0.25, -1.0, 2.0),
        ("stance_fraction_asymmetry", 0.35, -1.25, 2.5),
        ("left_normalized_force_p95", -0.10, -2.0, 2.5),
        ("right_normalized_force_p95", -0.10, -2.0, 2.5),
    )

    # A mild prior toward PD reflects the stated 58:41 class balance.
    # It affects the zero threshold but not the ranking or AUROC.
    prior_score = 0.35
    tail_slope = 0.20
    hidden = 2 * len(terms)
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((len(classes), hidden), dtype=np.float64)

    direction = np.zeros(len(classes), dtype=np.float64)
    direction[class_idx["parkinsons"]] = 0.5
    direction[class_idx["control"]] = -0.5
    b[:] = direction * prior_score

    for term_index, (name, coefficient, lower, upper) in enumerate(terms):
        j = idx[name]
        low_unit = 2 * term_index
        high_unit = low_unit + 1
        W0[:, j] = direction * coefficient

        # g(z) = z + (1-r)*relu(lower-z) - (1-r)*relu(z-upper).
        # Thus g is continuous and monotone, with slope r in either tail.
        W1[low_unit, j] = -1.0
        b1[low_unit] = lower
        W1[high_unit, j] = 1.0
        b1[high_unit] = -upper
        correction = direction * coefficient * (1.0 - tail_slope)
        W2[:, low_unit] = correction
        W2[:, high_unit] = -correction

    # Mean stride duration does not reveal stride length or walking speed.
    # Mean load can reflect weight distribution, and force IQR depends on
    # contact duration as well as loading; their directions are uncertain.
    # Their columns intentionally remain zero in both input matrices.
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
