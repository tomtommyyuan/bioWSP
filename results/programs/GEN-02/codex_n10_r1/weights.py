import numpy as np


def build(features, classes):
    """Return a hand-written distal-enrichment model for detected events.

    The output has a rough density scale, but its intended use is ranking.
    All coefficients and hinge locations are manually specified constants.
    """
    idx = {name: i for i, name in enumerate(features)}
    distance = idx["distance_to_nearest_chromosome_end_mb"]
    w0 = np.zeros((1, len(features)), dtype=float)
    w0[0, distance] = -0.0015

    # Male crossovers concentrate particularly strongly in the distal part
    # of each arm. A convex, decreasing hinge curve expresses this without
    # pretending that the standardized input has a known physical scale.
    hinges = [(-0.30, 0.004), (-0.70, 0.008), (-1.00, 0.020)]
    w1 = np.zeros((len(hinges), len(features)), dtype=float)
    b1 = np.zeros(len(hinges), dtype=float)
    w2 = np.zeros((1, len(hinges)), dtype=float)
    for h, (threshold, amplitude) in enumerate(hinges):
        w1[h, distance] = -1.0
        b1[h] = threshold
        w2[0, h] = amplitude

    # The remaining seven inputs deliberately have zero weights. Their
    # proposed broad-window corrections did not improve dev ordering.
    return {
        "W0": w0,
        "b": np.array([0.006]),
        "W1": w1,
        "b1": b1,
        "W2": w2,
    }
