"""Hand-written priors for monocyte promoter--enhancer contact detection.

The distance contribution is -3 * max(standardized_log_distance, -1).
Continuous activity contributions saturate, and promoter peak-presence flags
provide evidence even when a present peak's signal is near the training mean.
The score ranks assay detection; it is not a calibrated contact probability.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    detected = classes.index("detected")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    coefficients = {
        "log10_distance": -3.0,
        "other_end_enhancer_fraction": 0.12,
        "other_end_h3k4me1_fraction": 0.05,
        "other_end_h3k27ac_fraction": 0.08,
        "other_end_h3k4me1_signal": 0.20,
        "other_end_h3k27ac_signal": 0.55,
        "bait_h3k4me1_fraction": 0.10,
        "bait_h3k27ac_fraction": 0.10,
        "bait_h3k4me1_signal": 0.20,
        "bait_h3k27ac_signal": 0.20,
        "bait_h3k4me1_present": 0.20,
        "bait_h3k27ac_present": 0.25,
    }
    for name, coefficient in coefficients.items():
        if name.startswith("bait_"):
            coefficient *= 4.0
        elif name.startswith("other_end_"):
            coefficient *= 0.5
        W0[detected, idx[name]] = coefficient
    b[detected] = -4.0
    # A large coverage fraction or exceptionally strong peak is not itself
    # evidence of a specific loop. Limit its incremental contribution.
    limits = {
        "other_end_enhancer_fraction": 1.5,
        "other_end_h3k4me1_fraction": 1.5,
        "other_end_h3k27ac_fraction": 1.5,
        "other_end_h3k4me1_signal": 2.5,
        "other_end_h3k27ac_signal": 2.5,
        "bait_h3k4me1_fraction": 2.0,
        "bait_h3k27ac_fraction": 2.0,
        "bait_h3k4me1_signal": 2.5,
        "bait_h3k27ac_signal": 2.5,
    }
    W1 = np.zeros((len(limits) + 1, len(features)), dtype=np.float64)
    b1 = np.zeros(len(limits) + 1, dtype=np.float64)
    W2 = np.zeros((len(classes), len(limits) + 1), dtype=np.float64)
    for unit, (name, upper) in enumerate(limits.items()):
        W1[unit, idx[name]] = 1.0
        b1[unit] = -upper
        W2[detected, unit] = -W0[detected, idx[name]]
    # CHiCAGO accounts for the high local contact background. Plateau the
    # shortest-distance contribution, preserving a penalty at longer distances.
    W1[-1, idx["log10_distance"]] = -1.0
    b1[-1] = -1.0
    W2[detected, -1] = -3.0
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
