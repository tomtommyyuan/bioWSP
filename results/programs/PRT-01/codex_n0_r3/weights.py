"""Hand-written C18 retention model; no learned or fitted parameters."""

import numpy as np


def build(features, classes):
    """Return the fixed one-hidden-layer network in the supplied feature order."""
    idx = {name: j for j, name in enumerate(features)}
    if len(features) != 66 or len(idx) != 66 or len(classes) != 1:
        raise ValueError("Expected 66 distinct sequence features and one target")

    # Empirical C18-style residue contributions, in hydrophobicity units.
    # These are hand-selected chemical priors, not Kyte--Doolittle values.
    # In particular, aromatics retain strongly; D/E are largely protonated
    # under acidic LC conditions; C denotes carbamidomethylated cysteine.
    residue = {
        "A": 1.10, "C": 0.50, "D": 0.15, "E": 0.95,
        "F": 10.90, "G": -0.35, "H": -2.00, "I": 8.00,
        "K": -2.50, "L": 9.30, "M": 6.20, "N": -0.85,
        "P": 2.10, "Q": -0.40, "R": -2.20, "S": -0.15,
        "T": 0.65, "V": 5.00, "W": 12.25, "Y": 4.85,
    }

    # The nearby charged N terminus attenuates hydrophobic side chains.
    # Corrections are relative to the contributions already counted above.
    n_terminal = {
        "A": -0.50, "C": -0.20, "D": 0.30, "E": 0.10,
        "F": -2.50, "G": -0.20, "H": 0.50, "I": -2.40,
        "K": 1.20, "L": -3.00, "M": -1.80, "N": 0.50,
        "P": 0.30, "Q": 0.30, "R": 1.40, "S": 0.10,
        "T": -0.20, "V": -1.50, "W": -1.50, "Y": -0.90,
    }
    c_terminal = {
        "A": 0.00, "C": -0.10, "D": -0.20, "E": -0.20,
        "F": -0.40, "G": 0.00, "H": 0.20, "I": -0.30,
        "K": 0.50, "L": -0.30, "M": -0.20, "N": 0.00,
        "P": 0.10, "Q": 0.00, "R": 0.80, "S": 0.00,
        "T": 0.00, "V": -0.20, "W": -0.50, "Y": -0.30,
    }

    score = np.zeros(len(features), dtype=np.float64)
    for aa, coefficient in residue.items():
        score[idx["n_" + aa]] = coefficient
        score[idx["nterm_" + aa]] = n_terminal[aa]
        score[idx["cterm_" + aa]] = c_terminal[aa]

    # A hand-specified reference curve for a 15-residue peptide:
    # t = 4 + s - .27*(s-18)+ - .10*(s-30)+
    #             - .10*(s-45)+ - .18*(s-70)+.
    # Later elution therefore has diminishing sensitivity to added surface.
    # The intercept and slopes are gradient-scale priors, not calibration
    # against the unavailable standards or against an iRT reference scale.
    score_knots = (3.00, 18.00, 30.00, 45.00, 70.00, 95.00)
    time_knots = (7.00, 22.00, 30.76, 40.21, 53.46, 62.21)

    # Size weakens the contribution of a fixed hydrophobic surface:
    # s_effective = s / (1 + .015*(length-15)).
    # This denominator stays positive over the stated length range.
    # At each retention threshold, comparing s_effective with q is exactly
    # the affine comparison s - .015*q*length - .775*q > 0.
    # Smooth threshold ramps implement this relationship with one ReLU layer.
    # No division of input features or additional hidden layer is required.
    lower_time = 7.0
    band_minutes = 2.0
    band_count = 27
    length_rate = 0.015
    reference_length = 15.0
    transition_minutes = 4.0

    W1 = np.zeros((2 * band_count, len(features)), dtype=np.float64)
    b1 = np.zeros(2 * band_count, dtype=np.float64)
    W2 = np.zeros((1, 2 * band_count), dtype=np.float64)

    for band in range(band_count):
        time_level = lower_time + (band + 0.5) * band_minutes
        segment = 0
        while time_level > time_knots[segment + 1]:
            segment += 1
        dt = time_knots[segment + 1] - time_knots[segment]
        ds = score_knots[segment + 1] - score_knots[segment]
        score_per_minute = ds / dt
        threshold = score_knots[segment] + (
            time_level - time_knots[segment]
        ) * score_per_minute
        width = transition_minutes * score_per_minute

        row = score.copy()
        row[idx["length"]] -= length_rate * threshold
        offset = -threshold * (1.0 - length_rate * reference_length)
        j = 2 * band
        W1[j] = row
        W1[j + 1] = row
        b1[j] = offset + width / 2.0
        b1[j + 1] = offset - width / 2.0
        W2[0, j] = band_minutes / width
        W2[0, j + 1] = -band_minutes / width

    # Each ReLU pair contributes between zero and two minutes, so the
    # complete prediction stays between 7 and 61 minutes. Correlated summary
    # features (mass, kd_sum, n_basic, n_acidic, n_aromatic) are unused.
    return {
        "W0": np.zeros((1, len(features)), dtype=np.float64),
        "b": np.array([lower_time], dtype=np.float64),
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
