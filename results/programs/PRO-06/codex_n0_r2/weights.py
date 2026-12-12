"""Hand-specified sequence-only secondary-structure potentials.

No parameters are learned.  The tables are classical Chou--Fasman
propensities, and the remaining coefficients encode local structural rules.
"""

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def build(features, classes):
    if features is not None:
        raise ValueError("This model uses amino-acid sequences only")
    if list(classes) != ["helix", "strand", "coil"]:
        raise ValueError("Expected helix, strand, coil class order")

    # Classical dimensionless Chou--Fasman helix and sheet propensities.
    # Rows follow AMINO_ACIDS, not an alphabet inferred from any data.
    helix = np.array([
        1.42, 0.70, 1.01, 1.51, 1.13, 0.57, 1.00, 1.08, 1.16, 1.21,
        1.45, 0.67, 0.57, 1.11, 0.98, 0.77, 0.83, 1.06, 1.08, 0.69,
    ])
    strand = np.array([
        0.83, 1.19, 0.54, 0.37, 1.38, 0.75, 0.87, 1.60, 0.74, 1.30,
        1.05, 0.89, 0.55, 1.10, 0.93, 0.75, 1.19, 1.70, 1.37, 1.47,
    ])

    # A fixed, general protein composition (percent), used only to put the
    # published propensity scales on the same unit-mean scale.  It is not
    # measured from this benchmark or from synthetic examples.
    background = np.array([
        8.25, 1.37, 5.45, 6.75, 3.86, 7.07, 2.27, 5.96, 5.84, 9.66,
        2.42, 4.06, 4.70, 3.93, 5.53, 6.56, 5.34, 6.87, 1.08, 2.92,
    ])
    background /= background.sum()
    helix /= background @ helix
    strand /= background @ strand

    # The task gives these class priors.  Complete the three-state table by
    # assigning the probability left over after helix and sheet to coil.
    prior = np.array([0.318, 0.216, 0.466])
    coil = (1.0 - prior[0] * helix - prior[1] * strand) / prior[2]
    h_evidence = np.log(helix / coil)
    e_evidence = np.log(strand / coil)

    filters = []
    output_columns = []
    intercept = np.log(prior / prior[2])

    def add(weight, bias, output, pool="none", window=1):
        filters.append({
            "weight": np.asarray(weight, dtype=np.float64).tolist(),
            "bias": float(bias),
            "pool": pool,
            "window": int(window),
        })
        output_columns.append(np.asarray(output, dtype=np.float64))

    def linear(weight, output):
        # Make this ReLU an exactly linear channel.  Including zero in the
        # per-position minimum also covers unknown residues and padding.
        weight = np.asarray(weight, dtype=np.float64)
        shift = 1.0 - np.minimum(weight.min(axis=1), 0.0).sum()
        add(weight, shift, output)
        intercept[:] -= shift * np.asarray(output)

    def aa_values(mapping):
        return np.array([mapping.get(aa, 0.0) for aa in AMINO_ACIDS])

    # Neighbouring residues are correlated, so their evidence is discounted
    # and tapered.  Helices have longer sequence context than beta strands.
    # Keeping the central residue strongest preserves local boundaries.
    h_kernel = np.array([
        0.08, 0.14, 0.23, 0.34, 0.45, 0.55, 0.64, 1.00,
        0.64, 0.55, 0.45, 0.34, 0.23, 0.14, 0.08,
    ])
    e_kernel = np.array([0.10, 0.25, 0.45, 0.65, 1.00,
                         0.65, 0.45, 0.25, 0.10])
    linear(h_kernel[:, None] * h_evidence, [1.0, 0.0, 0.0])
    linear(e_kernel[:, None] * e_evidence, [0.0, 1.0, 0.0])

    # Cooperative support from a nearby favourable segment.  The thresholds
    # require evidence beyond one mildly favourable residue.  A small max
    # pool permits the segment to sit just to either side of its centre.
    h_seed = np.tile(h_evidence, (7, 1))
    h_seed -= aa_values({"P": 1.0, "G": 0.15})
    add(h_seed, -1.50, [0.18, 0.0, 0.0], "max", 3)
    e_seed = np.tile(e_evidence, (5, 1))
    e_seed -= aa_values({"P": 0.8})
    add(e_seed, -1.50, [0.0, 0.16, 0.0], "max", 3)

    # Proline lacks the backbone NH and restricts phi.  It is particularly
    # damaging inside either regular structure.  Upstream proline is less
    # damaging to a helix than downstream proline: it can precede its start.
    pro = aa_values({"P": 1.0})
    gly = aa_values({"G": 1.0})
    h_break = np.outer([0.05, 0.08, 0.10, 1.00, 0.42, 0.30, 0.18], pro)
    h_break += np.outer([0.00, 0.03, 0.06, 0.20, 0.08, 0.04, 0.00], gly)
    add(h_break, 0.0, [-1.0, 0.0, 0.0])
    e_break = np.outer([0.08, 0.25, 1.10, 0.25, 0.08], pro)
    e_break += np.outer([0.00, 0.00, 0.08, 0.00, 0.00], gly)
    add(e_break, 0.0, [0.0, -1.0, 0.0])

    # Several flexible/turn-favouring residues together support a loop more
    # strongly than an isolated glycine, asparagine or serine does.
    flexible = aa_values({"G": 0.70, "P": 0.90, "N": 0.30,
                          "D": 0.25, "S": 0.25})
    add(np.outer([0.40, 0.70, 1.00, 1.00, 1.00, 0.70, 0.40], flexible),
        -1.80, [0.0, 0.0, 0.45])

    # Chou--Fasman position-specific beta-turn factors, one row per amino
    # acid and one column per position in a four-residue turn.
    turn_factors = np.array([
        [0.060, 0.076, 0.035, 0.058],  # A
        [0.149, 0.050, 0.117, 0.128],  # C
        [0.147, 0.110, 0.179, 0.081],  # D
        [0.056, 0.060, 0.077, 0.064],  # E
        [0.059, 0.041, 0.065, 0.065],  # F
        [0.102, 0.085, 0.190, 0.152],  # G
        [0.140, 0.047, 0.093, 0.054],  # H
        [0.043, 0.034, 0.013, 0.056],  # I
        [0.055, 0.115, 0.072, 0.095],  # K
        [0.061, 0.025, 0.036, 0.070],  # L
        [0.068, 0.082, 0.014, 0.055],  # M
        [0.161, 0.083, 0.191, 0.091],  # N
        [0.102, 0.301, 0.034, 0.068],  # P
        [0.074, 0.098, 0.037, 0.098],  # Q
        [0.070, 0.106, 0.099, 0.085],  # R
        [0.120, 0.139, 0.125, 0.106],  # S
        [0.086, 0.108, 0.065, 0.079],  # T
        [0.062, 0.048, 0.028, 0.053],  # V
        [0.077, 0.013, 0.064, 0.167],  # W
        [0.082, 0.065, 0.114, 0.125],  # Y
    ])
    # Normalizing each position before taking logs makes zero padding neutral
    # rather than spuriously satisfying a large positive log-product bias.
    turn_weight = np.log(turn_factors.T / (7.5e-5 ** 0.25))
    add(turn_weight, -0.25, [0.0, 0.0, 0.22], "max", 3)
    # The first alignment is centred on turn position 2; this one is centred
    # on position 3. Together they favour the middle, with tapered end support.
    add(np.vstack([turn_weight, np.zeros((1, 20))]),
        -0.25, [0.0, 0.0, 0.22], "max", 3)

    # A deliberately coarse hydrophobic contrast, not a fitted embedding.
    hydrophobic = aa_values({
        "A": 0.35, "C": 0.70, "D": -0.70, "E": -0.70,
        "F": 1.00, "G": -0.15, "H": -0.10, "I": 1.00,
        "K": -0.70, "L": 1.00, "M": 0.90, "N": -0.50,
        "P": -0.10, "Q": -0.50, "R": -0.70, "S": -0.25,
        "T": 0.00, "V": 1.00, "W": 1.00, "Y": 0.80,
    })

    # An alpha helix turns about 100 degrees per residue.  Eight phase
    # projections detect a hydrophobic face without assuming its orientation.
    # Subtracting each projection's mean rejects uniform hydrophobic runs.
    positions = np.arange(-5, 6, dtype=np.float64)
    for phase in range(8):
        wave = np.cos(positions * (5.0 * np.pi / 9.0) + phase * np.pi / 4.0)
        wave -= wave.mean()
        weight = np.outer(wave, hydrophobic)
        weight -= aa_values({"P": 0.90, "G": 0.20})
        add(weight, -2.00, [0.20, 0.0, 0.0], "mean", 3)

    # Successive beta-strand side chains face opposite sides.  Both phases
    # are needed.  The long window rewards a sustained alternating face;
    # the short one also covers short strands.  Proline suppresses both.
    for width, threshold, gain in [(9, 2.30, 0.52), (5, 1.70, 0.24)]:
        alternating = (-1.0) ** np.arange(width)
        alternating -= alternating.mean()
        for sign in (-1.0, 1.0):
            weight = np.outer(sign * alternating, hydrophobic)
            weight -= aa_values({"P": 0.90, "G": 0.15})
            add(weight, -threshold, [-0.12 * gain, gain, 0.0], "mean", 3)

    return {
        "filters": filters,
        "V": np.stack(output_columns, axis=1).tolist(),
        "b": intercept.tolist(),
    }
