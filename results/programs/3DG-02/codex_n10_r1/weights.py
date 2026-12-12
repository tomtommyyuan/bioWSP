"""Hand-specified focal CTCF/cohesin occupancy score; no fitted parameters.

The 25 kb-radius window spans one quarter of the 100 kb-radius window.
Subtracting that fraction of the wider signal rewards local enrichment.
The output is a ranking score, not a calibrated boundary probability.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("strong_boundary")
    w = np.zeros((len(classes), len(features)), dtype=float)
    # Signal scales: 200 CTCF units and 100 RAD21 units. Cohesin receives
    # three times the normalized weight, reflecting retained extrusion
    # complexes. Peak density supplies a small secondary occupancy term.
    coefficients = {
        "ctcf_peak_density_25kb": 2.5,
        "ctcf_signal_sum_25kb": 0.005,
        "ctcf_peak_density_100kb": 0.0,
        "ctcf_signal_sum_100kb": -0.00125,
        "rad21_peak_density_25kb": 2.5,
        "rad21_signal_sum_25kb": 0.030,
        "rad21_peak_density_100kb": 0.0,
        "rad21_signal_sum_100kb": -0.0075,
        "ctcf_motif_density_25kb": 0.0,
        "ctcf_motif_density_100kb": 0.0,
    }
    for name, coefficient in coefficients.items():
        w[positive, idx[name]] = coefficient
    return {"W0": w, "b": np.zeros(len(classes), dtype=float)}
