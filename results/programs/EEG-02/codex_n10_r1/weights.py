"""Hand-written seizure score; no data access or parameter fitting."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    ictal = classes.index("ictal")
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    rows, offsets, outputs = [], [], []

    def linear(terms, scale=1.0):
        for name, value in terms.items():
            w0[ictal, idx[name]] += scale * value

    def hinge(terms, threshold, scale):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        offsets.append(-threshold)
        outputs.append(scale)

    def ramp(terms, low, high, scale):
        # scale * clip(weighted input - low, 0, high - low)
        hinge(terms, low, scale)
        hinge(terms, high, -scale)

    # Unsaturated increases preserve the ordering of large sustained bursts.
    linear({"line_length_mean_rel_db": 0.50,
            "line_length_max_rel_db": 0.15,
            "theta_mean_rel_db": 0.20,
            "alpha_mean_rel_db": 0.15,
            "gamma_mean_rel_db": -0.15,
            "delta_mean_rel_db": -0.10,
            "complexity_mean": -0.80,
            "entropy_mean": -5.0})
    hinge({"gamma_mean_db": 1.0, "beta_mean_db": -1.0}, -2.0, -0.25)
    hinge({"mobility_mean_hz": 1.0}, 18.0, -0.15)
    hinge({"line_length_max_rel_db": 1.0,
           "line_length_mean_rel_db": -1.0}, 12.0, -0.10)
    hinge({"line_length_mean_db": -1.0}, -48.0, -0.10)
    b[ictal] = -1.0
    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[ictal] = outputs
    return {"W0": w0, "b": b, "W1": np.asarray(rows),
            "b1": np.asarray(offsets), "W2": w2}
