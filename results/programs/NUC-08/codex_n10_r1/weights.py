"""Untrained, strand-symmetric sequence proxy for H3K36me3-marked gene bodies.

All constants are hand specified. This module uses no files, network, randomness,
processes, or fitted parameters. See FINAL.md for the dev comparisons.
"""

import numpy as np


def build(features, classes):
    """Return four convolutional filters and the two-class linear readout."""
    if list(classes) != ["no_H3K36me3", "H3K36me3"]:
        raise ValueError("Unexpected class order")

    def mean_filter(weight, bias):
        weight = np.asarray(weight, dtype=np.float64)
        return {
            "weight": weight,
            "bias": float(bias),
            "pool": "mean",
            "start": 0,
            "end": 1001 - len(weight),
        }

    # A, C, G, T channel order. Global GC is a broad proxy for genic sequence.
    global_gc = mean_filter([[0.0, 1.0, 1.0, 0.0]], 0.0)

    # Short GC-rich stretches can reflect exons within less GC-rich introns.
    # The pooled activation is the mean positive excess above 50% local GC.
    local_gc = mean_filter(
        np.tile([0.0, 1.0, 1.0, 0.0], (32, 1)) / 32.0, -0.5
    )

    # Exact CAG/CTG occurrences provide a weak coding/exonic sequence cue.
    # They are reverse complements and receive equal coefficients.
    cag = mean_filter([
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], -2.0)
    ctg = mean_filter([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ], -2.0)

    return {
        "filters": [global_gc, local_gc, cag, ctg],
        "V": np.array([[0.0, 0.0, 0.0, 0.0], [4.0, 12.0, 2.0, 2.0]]),
        # Fixed biological-prior offsets, unchanged from the evaluated recipe.
        "b": np.array([0.0, -1.8 - 0.1]),
    }
