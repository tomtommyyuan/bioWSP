"""Hand-set acoustic evidence for a murmur; no fitted parameters."""
import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("murmur_present")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    b[positive] = -1.20
    # Turbulent flow adds mid/high-frequency energy and fills quiet intervals.
    acoustic = {
        "envelope_autocorrelation_0p25_1p5_s": 1.00,
        "envelope_coefficient_of_variation": -0.50,
        "power_fraction_120_200_hz": 0.20,
        "power_fraction_200_400_hz": 0.35,
        "power_fraction_20_60_hz": -0.10,
        "power_fraction_400_800_hz": 0.05,
        "power_fraction_60_120_hz": -0.05,
        "spectral_entropy_20_800_hz": 0.10,
        "zero_crossings_per_second": 0.05,
    }
    for site in ("AV", "PV", "TV", "MV"):
        for summary, coefficient in acoustic.items():
            W0[positive, idx[site + "__" + summary]] = coefficient / 4.0
    return {"W0": W0, "b": b}
