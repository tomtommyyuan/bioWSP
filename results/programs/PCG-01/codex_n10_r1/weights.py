"""Hand-written murmur evidence, with one positive-evidence unit per site.

All constants were chosen manually. The same acoustic rule applies at each
location; feature and class positions are resolved by name. No data access,
randomness, optimization, or state is used by build().
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("murmur_present")
    negative = classes.index("murmur_absent")
    W0 = np.zeros((2, len(features)), dtype=float)
    b = np.zeros(2, dtype=float)
    # Favor a repeating, less peaked envelope and low/mid-frequency turbulence.
    # The highest band and zero crossings receive small artifact penalties:
    # high-frequency energy alone is ambiguous in an unsegmented recording.
    acoustic_weights = {
        "envelope_autocorrelation_0p25_1p5_s": 0.80,
        "envelope_coefficient_of_variation": -0.80,
        "power_fraction_120_200_hz": 1.20,
        "power_fraction_200_400_hz": 0.40,
        "power_fraction_20_60_hz": -0.15,
        "power_fraction_400_800_hz": -0.25,
        "power_fraction_60_120_hz": 0.40,
        "spectral_entropy_20_800_hz": 0.00,
        "zero_crossings_per_second": -0.10,
    }
    W1 = np.zeros((4, len(features)), dtype=float)
    b1 = np.zeros(4, dtype=float)
    W2 = np.zeros((2, 4), dtype=float)
    # Recorded-mask z-scores from TASK.md, not literal binary masks.
    recorded_values = {"AV": 0.40, "PV": 0.43, "TV": 0.48, "MV": 0.28}
    for row, location in enumerate(("AV", "PV", "TV", "MV")):
        for summary, weight in acoustic_weights.items():
            column = idx[location + "__" + summary]
            W0[positive, column] = 0.35 * weight / 4.0
            W1[row, column] = weight
        # A focal murmur can be audible at only one location. A ReLU gives
        # positive local evidence more weight than negative local evidence.
        # Missing sites have median-filled summaries and a strongly negative
        # mask shift, so their hidden unit is inactive.
        W1[row, idx[location + "__recorded_mask"]] = 4.0
        b1[row] = -0.5 - 4.0 * recorded_values[location]
        W2[positive, row] = 0.65 / 4.0
    # Approximate prevalence intercept; it has no effect on AUPRC ranking.
    b[positive] = -1.2
    b[negative] = 0.0
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
