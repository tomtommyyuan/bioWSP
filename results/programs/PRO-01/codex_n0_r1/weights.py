"""Hand-specified features for cleaved mammalian secretory signal peptides.

All constants are biochemical heuristics, not estimated from examples.  The
amino-acid order and class order are those specified in TASK.md.
"""

import numpy as np


def build(features, classes):
    aa = "ACDEFGHIKLMNPQRSTVWY"
    if tuple(classes) != ("no_signal_peptide", "signal_peptide"):
        raise ValueError("Unexpected class order")

    def scale(values):
        return np.array([values[a] for a in aa], dtype=np.float64)

    # A helix-compatible, membrane-insertion scale.  Leucine is particularly
    # characteristic of signal cores; alanine alone is weaker evidence.  A
    # buried charge or proline costs more than a serine/glycine interruption.
    hydro = scale(dict(
        A=0.45, C=0.85, D=-1.80, E=-1.80, F=1.05,
        G=-0.30, H=-0.65, I=1.10, K=-1.85, L=1.25,
        M=1.00, N=-0.85, P=-1.30, Q=-0.85, R=-1.90,
        S=-0.30, T=-0.05, V=1.00, W=0.85, Y=0.30,
    ))

    # Preferences at -3 and -1 relative to the cleavage boundary.  The -1
    # pocket is more restrictive; -3 can accommodate valine and some isoleucine.
    minus_three = scale(dict(
        A=1.00, C=0.60, D=-0.70, E=-0.70, F=-0.70,
        G=0.60, H=-0.40, I=0.10, K=-1.20, L=-0.40,
        M=-0.30, N=-0.20, P=-1.50, Q=-0.30, R=-1.20,
        S=0.80, T=0.70, V=0.70, W=-1.10, Y=-0.80,
    ))
    minus_one = scale(dict(
        A=1.20, C=0.80, D=-1.10, E=-1.10, F=-1.30,
        G=1.00, H=-1.10, I=-0.90, K=-1.60, L=-1.20,
        M=-1.00, N=-0.80, P=-2.00, Q=-0.90, R=-1.60,
        S=1.00, T=0.40, V=-0.25, W=-1.60, Y=-1.40,
    ))

    # The short c-region is less hydrophobic than the core.  A helix-breaking
    # proline is tolerated here, except at the two specific cleavage pockets.
    c_region = scale(dict(
        A=0.30, C=0.10, D=0.00, E=0.00, F=-0.65,
        G=0.45, H=-0.15, I=-0.65, K=-0.60, L=-0.65,
        M=-0.50, N=0.15, P=0.10, Q=0.15, R=-0.60,
        S=0.50, T=0.35, V=-0.30, W=-0.60, Y=-0.45,
    ))
    mature = scale(dict(
        A=0.00, C=-0.05, D=0.55, E=0.55, F=-0.25,
        G=0.20, H=0.05, I=-0.25, K=-0.35, L=-0.30,
        M=-0.20, N=0.30, P=0.25, Q=0.30, R=-0.40,
        S=0.25, T=0.15, V=-0.20, W=-0.25, Y=-0.05,
    ))

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, start, end, pool="max"):
        filters.append(dict(
            weight=np.asarray(weight, dtype=np.float64).copy(),
            bias=float(bias), pool=pool, start=int(start), end=int(end),
        ))
        coefficients.append(float(coefficient))

    def capped(weight, threshold, cap, coefficient, start, end):
        # For max pooling, subtracting the second hinge gives exactly
        # coefficient * min(relu(max_t response(t) - threshold), cap).
        # This is expressible entirely with the prescribed model operations.
        add(weight, -threshold, coefficient, start, end)
        add(weight, -threshold - cap, -coefficient, start, end)

    def repeated(vector, width, multiplier=1.0):
        return np.tile(vector * (multiplier / width), (width, 1))

    # Core evidence at several scales.  An early core gets an extra positional
    # bonus; the broad scan preserves some sensitivity to long signal peptides.
    # Saturation prevents extreme hydrophobicity from overwhelming cleavage.
    for width, threshold, early, broad in (
        (9, 0.30, 1.00, 0.25),
        (12, 0.24, 1.35, 0.38),
        (15, 0.18, 0.95, 0.28),
    ):
        weight = repeated(hydro, width)
        capped(weight, threshold, 0.88 - threshold, early,
               1, min(17, 26 - width))
        capped(weight, threshold, 0.88 - threshold, broad,
               1, min(27, 39 - width))

    add(repeated(hydro, 7), -0.58, 0.30, 1, 21)
    add(repeated(hydro, 18), -0.05, 0.45, 1, 2)

    def cleavage_template(core, c_length):
        boundary = core + c_length
        weight = np.zeros((boundary + 4, 20), dtype=np.float64)
        weight[:core] = 4.0 * hydro / core
        weight[core:boundary] = 0.55 * c_region / c_length
        weight[boundary - 3] += 0.45 * minus_three
        weight[boundary - 1] += 0.75 * minus_one
        weight[boundary:] = 0.65 * mature / 4
        # Proline immediately after a candidate cleavage is unfavorable.
        weight[boundary, aa.index("P")] -= 0.80
        return weight

    # A single convolution couples the h-region to the c-region and -3/-1
    # motif, so an unrelated small-residue motif is not scored on its own.
    # The boundary is the number of residues preceding the cleavage.
    for core, coefficient in ((8, 0.24), (11, 0.30),
                              (14, 0.26), (17, 0.14)):
        for c_length, factor in ((3, 0.85), (5, 1.00), (7, 0.80)):
            boundary = core + c_length
            capped(cleavage_template(core, c_length), 2.35, 2.50,
                   coefficient * factor,
                   max(1, 14 - boundary), min(19, 34 - boundary))

    # Longer leaders are possible, but a late hydrophobic patch is less
    # specific.  These separate scans cover cleavage boundaries 34 through 46.
    for core, coefficient in ((11, 0.12), (14, 0.11), (17, 0.075)):
        for c_length, factor in ((5, 1.00), (7, 0.80)):
            boundary = core + c_length
            capped(cleavage_template(core, c_length), 2.35, 2.50,
                   coefficient * factor,
                   max(1, 34 - boundary), min(28, 47 - boundary))

    # A softer core-to-polar transition also supports less canonical cleavage
    # sites.  Basic tails get no polar-tail reward (positive-inside topology).
    exit_scale = scale(dict(
        A=-0.15, C=-0.35, D=0.60, E=0.60, F=-0.90,
        G=0.70, H=0.15, I=-1.00, K=-0.25, L=-1.10,
        M=-0.80, N=0.50, P=0.65, Q=0.45, R=-0.30,
        S=0.70, T=0.50, V=-0.80, W=-0.80, Y=-0.40,
    ))
    for core, coefficient in ((9, 0.22), (12, 0.28), (15, 0.22)):
        weight = np.zeros((core + 5, 20), dtype=np.float64)
        weight[:core] = 3.0 * hydro / core
        weight[core:] = 1.2 * exit_scale / 5
        add(weight, -1.65, coefficient, 1, min(17, 25 - core))

    basic_tail = scale({a: (1.0 if a in "KR" else
                            -0.75 if a in "DE" else 0.0) for a in aa})
    for core, coefficient in ((9, -0.25), (12, -0.40), (15, -0.30)):
        weight = np.zeros((core + 6, 20), dtype=np.float64)
        weight[:core] = 2.0 * hydro / core
        weight[core:] = 4.0 * basic_tail / 6
        add(weight, -2.30, coefficient, 1, min(19, 31 - core))

    # Long, strongly hydrophobic stretches suggest an uncleaved membrane
    # anchor.  These are soft penalties: some real cleaved leaders are long.
    for width, threshold, coefficient in (
        (19, 0.65, -1.70), (23, 0.52, -2.20), (27, 0.40, -1.70),
    ):
        add(repeated(hydro, width), -threshold, coefficient,
            1, min(14, 37 - width))
    for width, threshold, coefficient in (
        (20, 0.65, -0.70), (24, 0.52, -0.85),
    ):
        add(repeated(hydro, width), -threshold, coefficient,
            12, min(33, 54 - width))

    # Weak n-region priors.  Stronger evidence always comes from the core and
    # its exit.  Numerous arginines are more typical of mitochondrial leaders.
    for residues, width, coefficient in (
        ("KR", 5, 0.055), ("DE", 12, -0.070), ("R", 24, -0.060),
    ):
        indicator = scale({a: float(a in residues) for a in aa})
        add(np.tile(indicator, (width, 1)), 0.0, coefficient, 1, 2)

    assert len(filters) == 64
    # The intercept is a fixed, conservative operating-point heuristic; it
    # has no effect on the requested ranking or AUROC and is not calibrated.
    V = np.zeros((2, len(filters)), dtype=np.float64)
    V[1] = coefficients
    return {"filters": filters, "V": V,
            "b": np.array([0.0, -3.20], dtype=np.float64)}
