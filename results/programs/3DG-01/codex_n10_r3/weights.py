"""Hand-written CTCF loop prior; no training or data access."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("called_loop")
    W0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)

    # Both occupied anchors are necessary; emphasize the weaker anchor.
    linear = {
        "log10_distance_bp": -2.5,
        "occupancy_left": 0.8,
        "occupancy_right": 0.8,
        "occupancy_min": 1.2,
        "motif_bits_left": 0.025,
        "motif_bits_right": 0.025,
        "motif_bits_min": 0.025,
        "motif_orientation_left": 0.2,
        "motif_orientation_right": -0.2,
        "convergent_orientation": 3.2,
        "motif_absent_left": -0.1,
        "motif_absent_right": -0.1,
        "motif_orientation_tied_left": -0.15,
        "motif_orientation_tied_right": -0.15,
    }
    for name, value in linear.items():
        W0[positive, idx[name]] = value
    b[positive] = -8.0

    # Very short separations are less readily resolved as isolated loop dots.
    W1 = np.zeros((5, len(features)), dtype=float)
    W1[0, idx["log10_distance_bp"]] = -1.0
    # Finite cohesin residence time further disfavors very long loops.
    W1[1, idx["log10_distance_bp"]] = 1.0
    # Once both peaks are strong, extra ChIP enrichment may be less informative.
    W1[2, idx["occupancy_left"]] = 1.0
    W1[3, idx["occupancy_right"]] = 1.0
    W1[4, idx["occupancy_min"]] = 1.0
    b1 = np.array([5.2, -5.7, -5.5, -5.5, -5.5])
    W2 = np.zeros((len(classes), 5), dtype=float)
    W2[positive, 0] = -6.0
    W2[positive, 1] = -3.0
    W2[positive, 2:] = [-0.4, -0.4, -0.6]
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
