"""Hand-set CTCF loop-ranking model; no training or data access."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    required = (
        "log10_distance_bp",
        "occupancy_left", "occupancy_right", "occupancy_min",
        "motif_bits_left", "motif_bits_right", "motif_bits_min",
        "motif_orientation_left", "motif_orientation_right",
        "convergent_orientation",
        "motif_absent_left", "motif_absent_right",
        "motif_orientation_tied_left", "motif_orientation_tied_right",
    )
    if len(idx) != 14 or set(idx) != set(required):
        raise ValueError("Expected the 14 specified CTCF-pair features")
    if len(classes) != 2 or set(classes) != {"not_called", "called_loop"}:
        raise ValueError("Expected not_called and called_loop")

    called = classes.index("called_loop")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    # A rare-event offset only: the task evaluates ranking, not calibration.
    b[called] = -6.4
    hidden_rows, hidden_biases, hidden_outputs = [], [], []

    def linear(name, coefficient, reference=0.0):
        W0[called, idx[name]] += coefficient
        b[called] -= coefficient * reference

    def hinge(coefficients, bias, output):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(bias)
        hidden_outputs.append(output)

    # A broad maximum around 50--100 kb, with progressively stronger
    # penalties into the megabase range. These are per-candidate preferences,
    # not a claim about the mode of the distribution of called loop lengths.
    distance = "log10_distance_bp"
    linear(distance, 2.0, reference=5.0)
    for knot, slope_change in (
        (4.7, -1.5),
        (4.9, -1.3),
        (5.2, -1.6),
        (5.6, -1.6),
        (6.0, -1.5),
    ):
        hinge({distance: 1.0}, -knot, slope_change)
        b[called] -= slope_change * max(5.0 - knot, 0.0)

    # Both barriers must be occupied. Emphasize the weaker anchor, while
    # retaining evidence from each anchor. Saturation prevents one extreme
    # ChIP signal from compensating indefinitely for a weak partner.
    linear("occupancy_min", 1.35, reference=4.2)
    hinge({"occupancy_min": 1.0}, -5.2, -0.95)
    hinge({"occupancy_min": 1.0}, -5.8, -0.40)
    for side in ("left", "right"):
        name = "occupancy_" + side
        linear(name, 0.40, reference=4.85)
        hinge({name: 1.0}, -5.5, -0.30)
        hinge({name: 1.0}, -6.0, -0.10)

    # Motif strength supplies modest additional support after measured
    # occupancy. No artificial jump in strength at the scan threshold.
    for name, coefficient, cap in (
        ("motif_bits_left", 0.025, 22.0),
        ("motif_bits_right", 0.025, 22.0),
        ("motif_bits_min", 0.040, 20.0),
    ):
        hinge({name: 1.0}, -8.28, coefficient)
        hinge({name: 1.0}, -cap, -coefficient)

    # Known convergent / tandem / divergent orientation scores are
    # 3 / 0 / -1. For unknown direction, 2.35, -0.38 and 1.73 approximate
    # log-mean-exp over the two equally plausible strands at each unknown
    # anchor. Missing motifs and tied strands thus remain usable evidence.
    orientation_score = {
        ("in", "in"): 3.0,
        ("in", "out"): 0.0,
        ("out", "in"): 0.0,
        ("out", "out"): -1.0,
        ("in", "unknown"): 2.35,
        ("unknown", "in"): 2.35,
        ("out", "unknown"): -0.38,
        ("unknown", "out"): -0.38,
        ("unknown", "unknown"): 1.73,
    }

    def states(side):
        orientation = "motif_orientation_" + side
        absent = "motif_absent_" + side
        tied = "motif_orientation_tied_" + side
        inward_sign = 1.0 if side == "left" else -1.0
        # Each expression is 1 exactly in its selected state and <= 0 in
        # other states, on valid inputs. Absent and tied are distinct states:
        # a tied best match exists, whereas an absent match does not.
        return (
            ("in", {orientation: inward_sign, absent: -2.0, tied: -2.0}),
            ("out", {orientation: -inward_sign, absent: -2.0, tied: -2.0}),
            ("unknown", {absent: 1.0}),
            ("unknown", {tied: 1.0}),
        )

    # Use the supplied convergence flag, gated off when a strand is tied.
    hinge({
        "convergent_orientation": 1.0,
        "motif_absent_left": -1.0,
        "motif_absent_right": -1.0,
        "motif_orientation_tied_left": -1.0,
        "motif_orientation_tied_right": -1.0,
    }, 0.0, 3.0)

    for left_state, left_expression in states("left"):
        for right_state, right_expression in states("right"):
            if (left_state, right_state) == ("in", "in"):
                continue
            output = orientation_score[left_state, right_state]
            if output == 0.0:
                continue
            coefficients = dict(left_expression)
            coefficients.update(right_expression)
            hinge(coefficients, -1.0, output)

    # Lack of a significant sequence match weakens evidence for a direct
    # CTCF barrier, but does not veto an occupied anchor. Ties are not absence.
    linear("motif_absent_left", -0.75)
    linear("motif_absent_right", -0.75)

    W1 = np.stack(hidden_rows)
    W2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    W2[called] = np.asarray(hidden_outputs, dtype=np.float64)
    return {
        "W0": W0,
        "b": b,
        "W1": W1,
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": W2,
    }
