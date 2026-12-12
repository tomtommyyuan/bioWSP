"""A fixed, biophysically motivated detector of cleaved secretory signals.

No data, fitting, external resources, or randomness are used. Positions and
residue preferences below are hand-selected; the two output rows encode a
single, uncalibrated signal-peptide decision margin.
"""

import numpy as np


def build(features, classes):
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    if tuple(classes) != ("no_signal_peptide", "signal_peptide"):
        raise ValueError("Unexpected class order")

    def vector(values):
        return np.array([values[aa] for aa in amino_acids], dtype=np.float64)

    # Membrane-core compatibility. Charged residues and proline interrupt a
    # signal helix. Alanine is useful, but weaker than bulky hydrophobes;
    # glycine and serine are tolerated interruptions, not core evidence.
    core = vector(dict(
        A=0.45, C=0.90, D=-2.40, E=-2.40, F=1.05,
        G=-0.30, H=-0.85, I=1.00, K=-2.30, L=1.10,
        M=0.95, N=-1.00, P=-1.40, Q=-0.85, R=-2.40,
        S=-0.40, T=-0.20, V=0.90, W=0.95, Y=0.45,
    ))

    # Signal peptidase I's small-residue preferences at -3 and -1.
    minus_three = vector(dict(
        A=1.00, C=0.60, D=-1.10, E=-1.10, F=-0.40,
        G=0.50, H=-0.60, I=0.10, K=-1.50, L=-0.10,
        M=-0.15, N=-0.20, P=-1.20, Q=-0.20, R=-1.50,
        S=0.80, T=0.80, V=0.80, W=-1.00, Y=-0.50,
    ))
    minus_one = vector(dict(
        A=1.00, C=0.80, D=-1.50, E=-1.50, F=-1.50,
        G=0.80, H=-1.00, I=-0.90, K=-1.80, L=-1.50,
        M=-1.20, N=-0.40, P=-2.00, Q=-0.50, R=-1.80,
        S=0.85, T=0.50, V=0.15, W=-1.80, Y=-1.40,
    ))

    # A short, less hydrophobic c-region bridges the helix and cleavage site.
    # Proline can end the helix, but is disfavored immediately around cleavage.
    c_region = vector(dict(
        A=0.50, C=0.30, D=-0.15, E=-0.15, F=-0.80,
        G=0.80, H=0.00, I=-0.65, K=-0.60, L=-0.80,
        M=-0.55, N=0.45, P=0.70, Q=0.45, R=-0.70,
        S=0.80, T=0.60, V=-0.40, W=-0.80, Y=-0.50,
    ))
    after_cut = vector(dict(
        A=0.05, C=-0.15, D=0.80, E=0.80, F=-0.65,
        G=0.40, H=0.40, I=-0.65, K=0.50, L=-0.65,
        M=-0.65, N=0.65, P=0.30, Q=0.65, R=0.50,
        S=0.55, T=0.55, V=-0.65, W=-0.65, Y=-0.35,
    ))
    positive = vector({aa: float(aa in "KR") for aa in amino_acids})
    negative = vector({aa: float(aa in "DE") for aa in amino_acids})
    proline = vector({aa: float(aa == "P") for aa in amino_acids})

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, start, end, pool="max"):
        weight = np.asarray(weight, dtype=np.float64)
        filters.append(dict(
            weight=weight,
            bias=float(bias),
            pool=pool,
            start=int(start),
            end=int(end),
        ))
        coefficients.append(float(coefficient))

    def uniform(width, residue_weights):
        return np.tile(residue_weights / width, (width, 1))

    # Main evidence: an uninterrupted hydrophobic patch beginning near the N
    # terminus. A difference of two pooled ReLUs caps each contribution:
    # relu(max_core - .25) - relu(max_core - .80).
    # Thus a fully hydrophobic anchor cannot increase this evidence indefinitely.
    for width, coefficient in ((8, 0.35), (10, 0.65), (12, 0.85),
                               (14, 0.80), (16, 0.55)):
        weight = uniform(width, core)
        add(weight, -0.25, coefficient, 1, 22)
        add(weight.copy(), -0.80, -coefficient, 1, 22)

    # A mild preference for short n-regions, with weaker support for the
    # genuinely long signals whose cores start further downstream.
    for width, coefficient in ((10, 0.20), (14, 0.20)):
        add(uniform(width, core), -0.30, coefficient, 1, 12)
    for width, coefficient in ((10, 0.18), (13, 0.20), (16, 0.16)):
        add(uniform(width, core), -0.35, coefficient, 22, 34)

    def cleavage_detector(h_width, c_width, coefficient, min_length,
                          max_length, last_core_start):
        # The cleavage is between offsets h_width+c_width-1 and
        # h_width+c_width. Four positions after it supply weak evidence for
        # leaving the membrane, without demanding a particular mature protein.
        cut = h_width + c_width
        width = cut + 4
        weight = np.zeros((width, 20), dtype=np.float64)
        weight[:h_width] = core / h_width
        weight[h_width:cut] = 0.18 * c_region / c_width
        weight[cut - 3] += 0.18 * minus_three
        weight[cut - 1] += 0.24 * minus_one
        weight[cut - 2] -= 0.12 * proline
        weight[cut:cut + 4] = 0.25 * after_cut / 4
        weight[cut] -= 0.40 * proline

        # Signal length is t + cut, since the initiator M occupies position 0.
        start = max(1, min_length - cut)
        end = min(last_core_start + 1, max_length - cut + 1, 71 - width)
        add(weight, -0.55, coefficient, start, end)

    # Local conjunctions, not an unaligned count of cleavage-like motifs.
    # Width normalization keeps the many spacings on comparable scales. The
    # family receives a fixed total output weight of 3.4.
    h_choices = ((8, 0.65), (11, 1.00), (14, 1.05), (17, 0.80))
    family_normalizer = 6 * sum(reliability for _, reliability in h_choices)
    for h_width, reliability in h_choices:
        for c_width in (3, 4, 5, 6, 7, 8):
            cleavage_detector(
                h_width, c_width, 3.40 * reliability / family_normalizer,
                min_length=14, max_length=35, last_core_start=22,
            )

    # Explicit coverage through the task's maximum signal length of 46.
    for h_width in (9, 12, 15, 18):
        for c_width in (4, 7):
            cleavage_detector(
                h_width, c_width, 0.075,
                min_length=35, max_length=46, last_core_start=33,
            )

    # Extended hydrophobicity favors an uncleaved membrane-spanning anchor.
    # These penalties are smaller than the positive core/cleavage evidence:
    # some genuine signal peptides also contain unusually long hydrophobic runs.
    for width, threshold, coefficient in ((19, 0.60, -0.60),
                                           (23, 0.50, -0.85),
                                           (27, 0.40, -0.65)):
        add(uniform(width, core), -threshold, coefficient, 1, 25)

    # A late helix alone is poor evidence of an N-terminal cleaved signal.
    for width, coefficient in ((11, -0.25), (15, -0.20), (19, -0.15)):
        add(uniform(width, core), -0.45, coefficient, 30, 51)

    # Positive-inside topology: several basic residues just after a hydrophobic
    # helix suggest a cytosolic flank. ReLU makes isolated basic residues weak;
    # both a core and a basic cluster are normally needed for activation.
    for h_width in (10, 14, 18):
        for gap in (1, 5):
            width = h_width + gap + 8
            weight = np.zeros((width, 20), dtype=np.float64)
            weight[:h_width] = 0.65 * core / h_width
            weight[h_width + gap:] = 0.25 * positive - 0.12 * negative
            add(weight, -1.10, -0.30, 1, 31)

    # Small n-region adjustments. A single basic residue is compatible with a
    # secretory signal; several acidic residues or extreme net positive charge
    # favor other N termini, including some mitochondrial targeting peptides.
    add(np.tile(0.20 * (positive - negative), (5, 1)),
        0.00, 0.25, 0, 1)
    add(np.tile(0.20 * negative, (10, 1)), -0.20, -0.50, 0, 1)
    add(np.tile(0.25 * (positive - negative), (18, 1)),
        -0.75, -0.50, 0, 1)

    output_weights = np.zeros((2, len(filters)), dtype=np.float64)
    output_weights[1] = coefficients
    return dict(filters=filters, V=output_weights,
                b=np.array([0.0, -2.0], dtype=np.float64))
