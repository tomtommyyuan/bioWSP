"""Hand-written monocyte promoter/enhancer contact ranking model.

All coefficients and breakpoints are explicit expert-rule constants.  The
five ReLU units implement a short-distance plateau, an activity imbalance
penalty, and diminishing returns for strong activity at either fragment.
"""

import numpy as np


def build(features, classes):
    """Return deterministic numpy weights in the supplied feature/class order."""
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("detected")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    # Polymer contact frequency declines steeply with genomic separation.
    # H3K27ac is the primary activity mark; H3K4me1 has weaker support.
    # Joint enhancer coverage already carries the highly redundant
    # other-end H3K27ac coverage information, so the latter gets zero weight.
    coefficients = {
        "log10_distance": -0.75,
        "other_end_enhancer_fraction": 0.40,
        "other_end_h3k4me1_fraction": 0.05,
        "other_end_h3k27ac_fraction": 0.00,
        "other_end_h3k4me1_signal": 0.15,
        "other_end_h3k27ac_signal": 0.50,
        "bait_h3k4me1_fraction": 0.10,
        "bait_h3k27ac_fraction": 0.40,
        "bait_h3k4me1_signal": 0.15,
        "bait_h3k27ac_signal": 0.35,
        "bait_h3k4me1_present": 0.10,
        "bait_h3k27ac_present": 0.40,
    }
    for name, coefficient in coefficients.items():
        W0[positive, idx[name]] = coefficient
    # A conservative offset for a rare detection label, not a calibrated
    # probability estimate; changing this offset would not affect ranking.
    b[positive] = -4.0
    # CHiCAGO already models the high short-range background: proximity
    # within the closest regime receives no additional significance bonus.
    W1 = np.zeros((5, len(features)), dtype=np.float64)
    W1[0, idx["log10_distance"]] = -1.0
    b1 = np.array([-1.5, 0.2, -0.2, -2.5, -2.5], dtype=np.float64)
    W2 = np.zeros((len(classes), 5), dtype=np.float64)
    W2[positive, 0] = -0.75
    # A pair with evidence of activity at both ends is more compelling
    # than one whose activity is concentrated entirely at one end. The
    # small offset accounts qualitatively for the uncentered promoter flags.
    for name, coefficient in coefficients.items():
        if name.startswith("other_end_"):
            W1[1, idx[name]] = coefficient
            W1[3, idx[name]] = coefficient
        elif name.startswith("bait_"):
            W1[1, idx[name]] = -coefficient
            W1[4, idx[name]] = coefficient
    W1[2] = -W1[1]
    W2[positive, 1:3] = -0.3
    # Very strong histone marks still help, with diminishing returns.
    W2[positive, 3:] = -0.5
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
