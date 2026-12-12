"""Hand-written CTCF loop score; no fitting or data access."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("called_loop")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden = []
    offsets = []
    outputs = []

    def linear(name, weight):
        W0[positive, idx[name]] += weight

    def hinge(coefficients, offset, weight):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient
        hidden.append(row)
        offsets.append(offset)
        outputs.append(weight)

    # A base-rate reference: 300 kb, occupancy 4.5 at each anchor,
    # 14-bit motifs, and no established convergent orientation.
    b[positive] = -7.5 + 2.4 * 5.5 - 1.8 * 4.5 - 0.10 * 14.0
    linear("log10_distance_bp", -2.4)
    # The minimum prevents one unusually strong peak rescuing a weak anchor.
    linear("occupancy_left", 0.4)
    linear("occupancy_right", 0.4)
    linear("occupancy_min", 1.0)
    linear("motif_bits_left", 0.025)
    linear("motif_bits_right", 0.025)
    linear("motif_bits_min", 0.05)
    linear("motif_orientation_left", 0.45)
    linear("motif_orientation_right", -0.45)
    linear("convergent_orientation", 2.8)

    # Balance extrusion distance against difficulty calling very short loops.
    # The distance contribution peaks at 150 kb.
    hinge({"log10_distance_bp": -1.0}, np.log10(150000.0), -4.8)
    # Strong peaks/motifs have diminishing returns.
    for side in ("left", "right"):
        hinge({"occupancy_" + side: 1.0}, -5.5, -0.3)
        hinge({"motif_bits_" + side: 1.0}, -18.0, -0.025)
    hinge({"occupancy_min": 1.0}, -5.5, -0.6)
    hinge({"motif_bits_min": 1.0}, -18.0, -0.05)

    W2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    W2[positive] = outputs
    return {"W0": W0, "b": b, "W1": np.asarray(hidden),
            "b1": np.asarray(offsets), "W2": W2}
