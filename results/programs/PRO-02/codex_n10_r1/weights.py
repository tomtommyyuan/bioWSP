"""Hand-specified sequence-chemistry filters for intrinsic disorder.

No parameters are learned.  All amino-acid scales and thresholds below are
fixed biochemical priors, and build has no side effects.
"""

import numpy as np


AA = "ACDEFGHIKLMNPQRSTVWY"

# TOP-IDP scale (Campen et al.): positive values favour disorder.
TOP_IDP = np.array([
    0.060, -0.020, 0.192, 0.736, -0.697, 0.166, 0.303, -0.486,
    0.586, -0.326, -0.397, 0.007, 0.987, 0.318, 0.180, 0.341,
    0.059, -0.121, -0.884, -0.510,
], dtype=float)

# Kyte-Doolittle hydropathy, scaled to the interval [0, 1].
HYDRO = (np.array([
    1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
    1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3,
], dtype=float) + 4.5) / 9.0


def build(features, classes):
    filters = []
    coeffs = []

    def membership(letters):
        return np.array([float(a in letters) for a in AA])

    def add(scale, width, coefficient, bias=0.0, pool="none", window=1):
        scale = np.asarray(scale, dtype=float)
        filters.append({
            "weight": np.tile(scale / width, (width, 1)),
            "bias": float(bias),
            "pool": pool,
            "window": window,
        })
        coeffs.append(float(coefficient))

    def linear(scale, width, coefficient, pool="none", window=1):
        # A pair of rectifiers implements a signed, un-clipped average.
        add(scale, width, coefficient, pool=pool, window=window)
        add(-np.asarray(scale), width, -coefficient, pool=pool, window=window)

    # Composition of the surrounding segment dominates single-residue identity.
    # Strengthen Cys/His evidence of metal-binding/compact domains; modestly
    # reward Arg and Asn in the polar, low-complexity regions common in mammals.
    propensity = (TOP_IDP - 0.30 * membership("C") - 0.20 * membership("H")
                  + 0.10 * membership("R") + 0.10 * membership("N"))
    linear(propensity, 31, 0.3)
    linear(propensity, 31, 4.9, pool="mean", window=65)
    linear(propensity, 9, 0.25)
    linear(propensity, 1, 0.02)

    # Hydrophobic depletion complements TOP-IDP, notably for Val and Cys.
    linear(0.45 - HYDRO, 31, 1.8, pool="mean", window=65)

    # A sufficiently large charge imbalance impedes a compact globular fold.
    charge = membership("KR") - membership("DE")
    add(charge, 31, 1.8, bias=-0.10, pool="mean", window=65)
    add(-charge, 31, 1.8, bias=-0.10, pool="mean", window=65)

    # Nonlinear rewards for low-complexity composition.  A hinge prevents an
    # isolated occurrence of a common residue from activating a repeat signal.
    for letters, threshold, coefficient in [
        ("P", 0.13, 2.0),
        ("S", 0.22, 1.5),
        ("Q", 0.18, 2.0),
        ("N", 0.18, 1.5),
        ("G", 0.22, 1.6),
        ("A", 0.28, 1.0),
        ("T", 0.23, 1.0),
        ("DE", 0.35, 1.0),
        ("KR", 0.35, 0.8),
        ("STP", 0.40, 1.2),
        ("QNGS", 0.52, 1.0),
    ]:
        add(membership(letters), 31, coefficient, bias=-threshold,
            pool="mean", window=65)

    # Hydrophobic clusters and cysteine-rich domains are evidence of order.
    add(membership("ILVFM WHY".replace(" ", "")), 21, -2.0, bias=-0.43,
        pool="mean", window=21)
    add(HYDRO, 19, -3.0, bias=-0.65, pool="max", window=9)
    add(membership("C"), 31, -3.0, bias=-0.065,
        pool="mean", window=31)

    # A scarcity of bulky hydrophobic side chains makes a buried folding core
    # difficult to form, including in neutral Gly/Asn/Gln-rich sequences.
    packing = (membership("ILVMFWY") + 0.7 * membership("C")
               + 0.25 * membership("A"))
    add(-packing, 31, 3.0, bias=0.25, pool="mean", window=65)

    # Four heptads with hydrophobic a/d positions can form an ordered coiled
    # coil even when the overall sequence is rich in Glu and Lys.  Max over
    # seven alignments makes this independent of the heptad's phase.
    core = membership("ILVM") + 0.5 * membership("AFY")
    coil = np.tile(-0.08 * membership("P") - 0.015 * membership("G"),
                   (28, 1))
    for j in (0, 3, 7, 10, 14, 17, 21, 24):
        coil[j] += core / 8.0
    filters.append({"weight": coil, "bias": -0.60,
                    "pool": "max", "window": 7})
    coeffs.append(-3.0)

    # Missing residues contribute zero.  A constant-channel filter measures
    # missing context explicitly, giving a modest terminal-disorder prior and
    # partially compensating for dilution of composition at either end.
    add(-np.ones(20), 31, 0.8, bias=1.0, pool="mean", window=65)
    add(-np.ones(20), 31, 0.35, bias=1.0)

    return {
        "filters": filters,
        "V": np.array([np.zeros(len(coeffs)), coeffs], dtype=float),
        "b": np.array([0.0, -0.95], dtype=float),
    }
