"""Hand-specified, sequence-only intrinsic-disorder model; no fitted parameters."""

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Published TOP-IDP residue propensities, in the task's amino-acid order.
TOP_IDP = (
    0.060, -0.020, 0.192, 0.736, -0.697,
    0.166, 0.303, -0.486, 0.586, -0.326,
    -0.397, 0.007, 0.987, 0.318, 0.180,
    0.341, 0.059, -0.121, -0.884, -0.510,
)

# Kyte-Doolittle hydropathy, subsequently mapped from [-4.5, 4.5] to [0, 1].
HYDROPATHY = (
    1.8, 2.5, -3.5, -3.5, 2.8,
    -0.4, -3.2, 4.5, -3.9, 3.8,
    1.9, -3.5, -1.6, -3.5, -4.5,
    -0.8, -0.7, 4.2, -0.9, -1.3,
)


def build(features, classes):
    """Return 30 fixed convolutional filters and two uncalibrated class scores.

    All coefficients are biochemical priors. No input examples, fitting,
    randomness, filesystem access, or external resources are used here.
    """
    if tuple(classes) != ("ordered", "disordered"):
        raise ValueError("Expected classes ('ordered', 'disordered').")

    filters = []
    coefficients = []
    intercept = -0.65  # Only a common ranking-independent score offset.

    def vector(mapping):
        return np.array([mapping.get(aa, 0.0) for aa in AMINO_ACIDS], dtype=float)

    def add(weight, bias, coefficient, pool="mean", window=31):
        filters.append({
            "weight": np.asarray(weight, dtype=float),
            "bias": float(bias),
            "pool": pool,
            "window": int(window),
        })
        coefficients.append(float(coefficient))

    def composition(values, width, bias, coefficient, window=31):
        # A pre-pooling activation is the local average of these residue values.
        row = np.asarray(values, dtype=float) / float(width)
        add(np.tile(row, (width, 1)), bias, coefficient,
            pool="none" if window == 1 else "mean", window=window)

    def linear(values, width, coefficient, window):
        nonlocal intercept
        # Values used here lie in [-1, 1]. This shift makes ReLU exactly linear,
        # including at sequence ends; the output bias cancels the shift.
        composition(values, width, 1.0, coefficient, window)
        intercept -= coefficient

    propensity = np.array(TOP_IDP, dtype=float)
    linear(propensity, 1, 0.35, 9)
    linear(propensity, 1, 1.15, 31)
    linear(propensity, 31, 2.50, 65)

    hydropathy = (np.array(HYDROPATHY, dtype=float) + 4.5) / 9.0
    # FoldIndex-inspired term: 1.5 * (|net charge| - 2.785 * hydropathy).
    # Centering hydropathy prevents zero padding from masquerading as a highly
    # hydrophilic residue. Its constant reference has no interior ranking effect.
    linear(hydropathy - 0.40, 31, -1.5 * 2.785, 41)
    charge = vector({"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.05})
    composition(charge, 31, 0.0, 1.5, 41)
    composition(-charge, 31, 0.0, 1.5, 41)

    packing = vector({
        "A": 0.10, "C": 0.80, "F": 1.0, "H": 0.20, "I": 1.0,
        "L": 1.0, "M": 1.0, "T": 0.10, "V": 1.0, "W": 1.0, "Y": 1.0,
    })
    # Distributed core-forming residues, concentrated hydrophobic patches, and
    # unusually strong depletion of core-forming residues are distinct signals.
    composition(packing, 31, -0.26, -2.4, 31)
    composition(packing, 11, -0.48, -2.0, 15)
    composition(-packing, 31, 0.16, 3.0, 31)

    charged_fraction = vector({aa: 1.0 for aa in "DEKR"})
    # Charge-balanced polyampholytes can be disordered despite low net charge.
    composition(charged_fraction - 0.7 * packing, 31, -0.30, 1.2, 31)

    # Positive-part concentration features approximate the relevant part of
    # low sequence complexity. Enrichment in hydrophobic residues is deliberately
    # not rewarded. Thresholds and strengths are hand-selected biochemical priors.
    enrichment = (
        ("A", 0.28, 0.9), ("D", 0.22, 1.6), ("E", 0.25, 1.7),
        ("G", 0.28, 1.3), ("H", 0.20, 1.0), ("K", 0.25, 1.5),
        ("N", 0.22, 2.5), ("P", 0.23, 2.4), ("Q", 0.23, 2.5),
        ("R", 0.25, 1.2), ("S", 0.28, 2.4), ("T", 0.27, 1.6),
    )
    for aa, threshold, strength in enrichment:
        composition(vector({aa: 1.0}), 31, -threshold, strength, 31)

    composition(vector({"S": 1.0, "P": 1.0, "T": 0.7}), 31, -0.38, 2.0, 31)
    composition(vector({aa: 1.0 for aa in "GSQN"}), 31, -0.55, 1.8, 31)
    composition(vector({"P": 1.0, "Q": 1.0}), 31, -0.38, 1.5, 31)

    # TOP-IDP alone gives cysteine little ordering weight. Cysteine enrichment
    # additionally suggests disulfide-stabilized or metal-binding domains.
    cysteine = vector({"C": 1.0})
    linear(cysteine, 31, -1.5, 31)
    composition(cysteine, 31, -0.065, -4.0, 31)

    # Four heptads with hydrophobic a/d positions indicate a possible coiled coil.
    # Penalize helix breakers. Scanning and a short max pool cover all registers.
    helix_core = vector({
        "L": 1.0, "I": 1.0, "V": 1.0, "M": 1.0, "F": 0.85,
        "Y": 0.70, "W": 0.65, "A": 0.45, "C": 0.55, "T": 0.10,
    })
    coiled_coil = np.tile(0.20 * charged_fraction / 28.0, (28, 1))
    for position in (0, 3, 7, 10, 14, 17, 21, 24):
        coiled_coil[position] += helix_core / 8.0
    coiled_coil[:, AMINO_ACIDS.index("P")] -= 0.20
    coiled_coil[:, AMINO_ACIDS.index("G")] -= 0.055
    add(coiled_coil, -0.72, -2.2, pool="max", window=9)

    # Gly-X-Y periodicity plus proline in X/Y distinguishes collagen-like repeats
    # from generic glycine-rich IDRs. Glycine outside the periodic register counts
    # against the detector, so poly-G and RGG repeats do not trigger it.
    collagen = np.zeros((30, 20), dtype=float)
    for position in range(30):
        if position % 3 == 0:
            collagen[position, AMINO_ACIDS.index("G")] = 1.0 / 10.0
        else:
            collagen[position, AMINO_ACIDS.index("P")] = 0.8 / 20.0
            collagen[position, AMINO_ACIDS.index("G")] = -0.3 / 20.0
    add(collagen, -1.0, -6.5, pool="max", window=5)

    # Weak terminal prior, encoded solely by absent residues beyond an end.
    composition(-np.ones(20, dtype=float), 31, 1.0, 0.25, 15)

    output_weights = np.zeros((2, len(filters)), dtype=float)
    output_weights[1] = np.array(coefficients, dtype=float)
    return {
        "filters": filters,
        "V": output_weights,
        "b": np.array([0.0, intercept], dtype=float),
    }
