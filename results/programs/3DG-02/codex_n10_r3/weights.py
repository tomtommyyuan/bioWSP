"""Hand-written CTCF/cohesin occupancy score; no fitted parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros(len(features), dtype=float)
    # Two peaks in a 50 kb window are 0.04 peaks/kb. Signal scales are
    # rounded, biologically motivated reference levels in the supplied units.
    w[idx["ctcf_peak_density_25kb"]] = 0.1 / 0.04
    w[idx["ctcf_signal_sum_25kb"]] = 1.0 / 250.0
    w[idx["rad21_peak_density_25kb"]] = 0.1 / 0.04
    w[idx["rad21_signal_sum_25kb"]] = 1.0 / 125.0
    # Strong contrast: subtract twice the surrounding annulus's signal
    # density. Up to a positive scale this is local - 0.4 * total.
    w[idx["ctcf_signal_sum_100kb"]] = -0.4 / 250.0
    w[idx["rad21_signal_sum_100kb"]] = -0.4 / 125.0
    W0 = np.zeros((len(classes), len(features)), dtype=float)
    W0[classes.index("strong_boundary")] = w
    return {"W0": W0, "b": np.zeros(len(classes), dtype=float)}
