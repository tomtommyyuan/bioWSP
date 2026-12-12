"""Hand-set nitrogen CCS priors, compiled into a one-hidden-layer model.

There is no training or parameter search. The hidden units implement linear
interpolation of three explicitly specified mass/area laws. All mass knots,
curve parameters, and composition corrections below are fixed physical priors.
"""

import numpy as np


# CCS in A^2 as a function of neutral mass m in kDa:
#     offset + scale * m**exponent
# The compact-ion exponent starts at the volume-to-area value, 2/3.
# Higher charge increases the area and its excess becomes relatively smaller
# as mass increases. These are estimates, not fits to a calibration set.
CURVES = (
    (2, 100.0, 230.0, 2.0 / 3.0),
    (3, 140.0, 255.0, 0.64),
    (4, 160.0, 300.0, 0.62),
)

# Denser knots cover the stated mass range; the remaining knots cover long
# peptides. Secant slopes merely translate the chosen curves into ReLU form.
MASS_KNOTS = (
    0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50,
    2.80, 3.20, 3.60, 4.20, 5.00, 6.00, 7.00, 8.00, 9.50, 11.00, 12.00,
)

# Approximate residue volumes (A^3) and monoisotopic residue masses (Da).
# C includes carbamidomethylation: its added amide occupies less volume per
# dalton than a hydrocarbon side chain. These volumes only make a small,
# deliberately attenuated correction to the mass-based prediction.
RESIDUES = {
    "A": (88.6, 71.037114),
    "C": (168.0, 160.030649),
    "D": (111.1, 115.026943),
    "E": (138.4, 129.042593),
    "F": (189.9, 147.068414),
    "G": (60.1, 57.021464),
    "H": (153.2, 137.058912),
    "I": (166.7, 113.084064),
    "K": (168.6, 128.094963),
    "L": (166.7, 113.084064),
    "M": (162.9, 131.040485),
    "N": (114.1, 114.042927),
    "P": (112.7, 97.052764),
    "Q": (143.8, 128.058578),
    "R": (173.4, 156.101111),
    "S": (89.0, 87.032028),
    "T": (116.1, 101.047679),
    "V": (140.0, 99.068414),
    "W": (227.8, 186.079313),
    "Y": (193.6, 163.063329),
}


def build(features, classes):
    """Return deterministic numpy weights in the requested feature order."""
    if len(classes) != 1:
        raise ValueError("This model predicts one CCS target.")
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique.")

    width = len(features)
    w0 = np.zeros((1, width), dtype=np.float64)
    b = np.zeros(1, dtype=np.float64)

    # A reference specific volume of 1.23 A^3/Da is close to that of a
    # protein. The response, 0.055 A^2 per equivalent Da, is less than half
    # the typical mass derivative, so uncertain residue effects stay small.
    for aa, (volume, residue_mass) in RESIDUES.items():
        w0[0, idx["n_" + aa]] += 0.055 * (volume / 1.23 - residue_mass)

    # Slightly more backbone at a fixed mass permits a larger envelope.
    # Center at 111 Da/residue and exclude terminal water from residue mass.
    w0[0, idx["length"]] += 0.50
    w0[0, idx["mass"]] -= 0.50 / 111.0
    b[0] += 0.50 * 18.010565 / 111.0

    # A small allowance for proline's rigid ring and disrupted regular
    # backbone packing. Position-dependent cis/trans effects are unknown.
    w0[0, idx["n_P"]] += 0.80

    knots = np.asarray(MASS_KNOTS, dtype=np.float64)
    rows, biases, output_weights = [], [], []

    # For a valid peptide of at most 55 residues, mass is below 12 kDa.
    # An inactive charge branch receives -32 kDa, making every unit zero.
    # Exactly one branch is active, as specified by the input contract.
    gate = 32.0

    def add_hinge(charge, knot, coefficient):
        row = np.zeros(width, dtype=np.float64)
        row[idx["mass"]] = 0.001
        row[idx["charge_is_" + str(charge)]] = gate
        rows.append(row)
        biases.append(-gate - knot)
        output_weights.append(coefficient)

    for charge, offset, scale, exponent in CURVES:
        values = offset + scale * knots**exponent
        slopes = np.diff(values) / np.diff(knots)

        # f(m) = intercept + s0*m + sum(ds_i * relu(m - knot_i)).
        w0[0, idx["charge_is_" + str(charge)]] += (
            values[0] - slopes[0] * knots[0]
        )
        add_hinge(charge, 0.0, slopes[0])
        for j in range(1, len(slopes)):
            add_hinge(charge, knots[j], slopes[j] - slopes[j - 1])

    return {
        "W0": w0,
        "b": b,
        "W1": np.asarray(rows, dtype=np.float64),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": np.asarray(output_weights, dtype=np.float64)[None, :],
    }
