"""Hand-written CTCF loop-ranking prior; no training or data access."""

import numpy as np


def build(features, classes):
    """Return an affine model plus 22 manually specified ReLU units.

    All effects are on called_loop minus not_called. The latter logit is
    identically zero. Constants encode biological priors, not fitted effects.
    """
    expected = {
        "log10_distance_bp", "occupancy_left", "occupancy_right",
        "occupancy_min", "motif_bits_left", "motif_bits_right",
        "motif_bits_min", "motif_orientation_left", "motif_orientation_right",
        "convergent_orientation", "motif_absent_left", "motif_absent_right",
        "motif_orientation_tied_left", "motif_orientation_tied_right",
    }
    if len(features) != 14 or set(features) != expected:
        raise ValueError("Expected the 14 named CTCF-pair features")
    if len(classes) != 2 or set(classes) != {"not_called", "called_loop"}:
        raise ValueError("Expected not_called and called_loop")

    idx = {name: i for i, name in enumerate(features)}
    called = classes.index("called_loop")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    rows, biases, effects = [], [], []

    def linear(name, effect, reference=0.0):
        W0[called, idx[name]] += effect
        b[called] -= effect * reference

    def hinge(terms, threshold, effect):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        biases.append(-threshold)
        effects.append(effect)

    # A conservative offset only: the task rewards ranking, and there is no
    # information with which to calibrate probabilities or a decision cutoff.
    b[called] = -6.5

    # Distance in log10(bp). Slopes are +2.0, -1.2, -2.8, then -4.2.
    # The gentle short-distance taper acknowledges proximity to the diagonal;
    # the longer-distance decline combines encounter frequency and detectability.
    distance = "log10_distance_bp"
    linear(distance, 2.0, 4.7)
    hinge({distance: 1.0}, 4.7, -3.2)
    hinge({distance: 1.0}, 5.2, -1.6)
    hinge({distance: 1.0}, 5.7, -1.4)

    # Both anchors must retain CTCF/cohesin. Emphasize the weaker anchor, but
    # retain some evidence from the stronger one. Benefits saturate at 6.2.
    for side in ("left", "right"):
        name = "occupancy_" + side
        linear(name, 0.65, 4.5)
        hinge({name: 1.0}, 5.6, -0.40)
        hinge({name: 1.0}, 6.2, -0.25)
    linear("occupancy_min", 1.30, 4.5)
    hinge({"occupancy_min": 1.0}, 5.4, -0.80)
    hinge({"occupancy_min": 1.0}, 6.2, -0.50)

    # Motif strength supplies modest, capped evidence beyond the scan cutoff.
    # A missing match (zero) is not treated as a measured zero-bit affinity.
    for name, effect, ceiling in (
        ("motif_bits_left", 0.035, 20.0),
        ("motif_bits_right", 0.035, 20.0),
        ("motif_bits_min", 0.040, 18.0),
    ):
        hinge({name: 1.0}, 8.28, effect)
        hinge({name: 1.0}, ceiling, -effect)

    # Reliable convergent motifs receive +2.9 in total; tandem motifs receive
    # zero and divergent motifs -0.5. Tied or missing strands give no direction.
    for side, inward_sign in (("left", 1.0), ("right", -1.0)):
        orientation = "motif_orientation_" + side
        absent = "motif_absent_" + side
        tied = "motif_orientation_tied_" + side
        hinge({orientation: inward_sign, absent: -1.0, tied: -1.0}, 0.0, 0.25)
        hinge({orientation: -inward_sign, absent: -1.0, tied: -1.0}, 0.0, -0.25)
        linear(absent, -0.15)

    hinge({
        "convergent_orientation": 1.0,
        "motif_absent_left": -1.0,
        "motif_absent_right": -1.0,
        "motif_orientation_tied_left": -1.0,
        "motif_orientation_tied_right": -1.0,
    }, 0.0, 2.40)

    # An unknown direction can still be inward. Give limited partial support
    # when the other anchor is reliably inward, without trusting the tied sign.
    for unknown, known, inward_sign in (
        ("left", "right", -1.0), ("right", "left", 1.0)
    ):
        hinge({
            "motif_absent_" + unknown: 1.0,
            "motif_orientation_tied_" + unknown: 1.0,
            "motif_orientation_" + known: inward_sign,
            "motif_absent_" + known: -1.0,
            "motif_orientation_tied_" + known: -1.0,
        }, 1.0, 0.80)

    W1 = np.stack(rows)
    b1 = np.asarray(biases, dtype=np.float64)
    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[called] = effects
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
