"""Hand-set nuclear morphology score; no data access or parameter fitting."""

import numpy as np


def build(features, classes):
    """Return a deterministic, softly capped additive model in raw input units.

    Each group averages related measurements after subtracting the supplied
    training medians and dividing by a hand-chosen, round measurement scale.
    The group weights express morphology priorities, not estimated effects.
    """
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != 30 or len(features) != 30:
        raise ValueError("Expected 30 distinct nuclear measurements")
    if len(classes) != 2 or set(classes) != {"benign", "malignant"}:
        raise ValueError("Expected benign and malignant classes")

    # (importance, lower bend, upper bend, slope beyond bends, measurements)
    # A measurement is (name, supplied median, manual scale, group share).
    groups = (
        (1.80, -2.0, 3.0, 0.25, (
            ("radius_worst", 14.98, 3.0, 0.80),
            ("radius_mean", 13.38, 2.5, 0.20),
        )),
        (1.80, -1.75, 2.5, 0.15, (
            ("concave_points_worst", 0.09975, 0.05, 0.70),
            ("concave_points_mean", 0.03515, 0.025, 0.30),
        )),
        (0.25, -1.0, 2.0, 0.10, (
            ("concavity_worst", 0.221, 0.20, 0.70),
            ("concavity_mean", 0.06181, 0.10, 0.30),
        )),
        (0.75, -2.0, 2.0, 0.25, (
            ("texture_mean", 18.9, 5.0, 0.60),
            ("texture_worst", 25.47, 7.0, 0.40),
        )),
        (0.35, -2.0, 2.0, 0.15, (
            ("smoothness_worst", 0.1324, 0.025, 0.80),
            ("smoothness_mean", 0.09687, 0.015, 0.20),
        )),
        (0.40, -0.75, 1.5, 0.10, (
            ("radius_se", 0.3331, 0.30, 1.0),
        )),
    )

    score_w = np.zeros(len(features), dtype=np.float64)
    # The median reference profile receives a modest benign-side offset.
    # This is a manual decision threshold, not a calibrated log odds estimate.
    score_b = -1.0
    hidden_w = []
    hidden_b = []
    hidden_output = []

    for importance, low, high, tail_slope, measurements in groups:
        direction = np.zeros(len(features), dtype=np.float64)
        offset = 0.0
        for name, median, scale, share in measurements:
            coefficient = share / scale
            direction[idx[name]] += coefficient
            offset -= coefficient * median

        # For z = direction @ x + offset:
        # softcap(z) = z + (1-tail)*relu(low-z)
        #                - (1-tail)*relu(z-high).
        # Its slope is 1 inside the bends and tail_slope outside them.
        score_w += importance * direction
        score_b += importance * offset
        hidden_w.extend((-direction, direction))
        hidden_b.extend((low - offset, offset - high))
        bend_weight = importance * (1.0 - tail_slope)
        hidden_output.extend((bend_weight, -bend_weight))

    w1 = np.asarray(hidden_w, dtype=np.float64)
    b1 = np.asarray(hidden_b, dtype=np.float64)
    output = np.asarray(hidden_output, dtype=np.float64)
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    w2 = np.zeros((len(classes), len(hidden_w)), dtype=np.float64)
    for label, sign in (("benign", -0.5), ("malignant", 0.5)):
        row = classes.index(label)
        w0[row] = sign * score_w
        b[row] = sign * score_b
        w2[row] = sign * output
    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
