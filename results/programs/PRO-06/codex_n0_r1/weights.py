import numpy as np


AA = "ACDEFGHIKLMNPQRSTVWY"


def build(features, classes):
    """A fixed, hand-designed sequence-only secondary-structure model.

    No parameters are estimated from sequences, labels, or evaluation results.
    The only computation here translates biological constants into CNN weights.
    """
    if tuple(classes) != ("helix", "strand", "coil"):
        raise ValueError("Expected classes in helix, strand, coil order")

    filters = []
    columns = []
    prior = np.array([0.318, 0.216, 0.466], dtype=np.float64)
    intercept = np.log(prior / prior[2])

    def add(weight, bias, output, pool="none", window=1):
        filters.append({
            "weight": np.asarray(weight, dtype=np.float64),
            "bias": float(bias),
            "pool": pool,
            "window": int(window),
        })
        columns.append(np.asarray(output, dtype=np.float64))

    def add_linear(weight, output):
        # Make ReLU an exact identity for this signed convolution. Padding is
        # included in the lower bound; the offset cancels in the output bias.
        lower_bound = np.minimum(weight.min(axis=1), 0.0).sum()
        offset = 1.0 - lower_bound
        output = np.asarray(output, dtype=np.float64)
        add(weight, offset, output)
        intercept[:] -= offset * output

    # Classic Chou--Fasman alpha-helix and beta-strand propensities, in AA order.
    alpha = np.array([
        1.42, 0.70, 1.01, 1.51, 1.13, 0.57, 1.00, 1.08, 1.16, 1.21,
        1.45, 0.67, 0.57, 1.11, 0.98, 0.77, 0.83, 1.06, 1.08, 0.69,
    ])
    beta = np.array([
        0.83, 1.19, 0.54, 0.37, 1.38, 0.75, 0.87, 1.60, 0.74, 1.30,
        1.05, 0.89, 0.55, 1.10, 0.93, 0.75, 1.19, 1.70, 1.37, 1.47,
    ])
    # Coil is the complement, not just the beta-turn category. This keeps the
    # three single-residue probabilities consistent with the stated priors.
    coil = (1.0 - prior[0] * alpha - prior[1] * beta) / prior[2]
    emission = np.stack((alpha, beta, coil))

    # A stationary, reversible three-state chain with typical run lengths of
    # ten helical and five strand residues. Regular structures connect through
    # coil. These are structural assumptions, not measured run-length fits.
    transition = np.array([
        [0.90, 0.00, 0.10],
        [0.00, 0.80, 0.20],
        [prior[0] * 0.10 / prior[2], prior[1] * 0.20 / prior[2], 0.0],
    ])
    transition[2, 2] = 1.0 - transition[2, :2].sum()

    # Approximate local likelihood ratios in a 17-residue neighborhood. Each
    # flank is marginalized over possible intervening state changes. Discount
    # neighbors because their evidence is correlated; retain a strong center.
    kernels = np.zeros((2, 17, 20), dtype=np.float64)
    kernels[:, 8, :] = 1.15 * np.log(emission[:2] / emission[2])
    propagated = np.eye(3)
    for distance in range(1, 9):
        propagated = propagated @ transition
        neighbor_emission = propagated @ emission
        contribution = 0.55 * np.log(
            neighbor_emission[:2] / neighbor_emission[2]
        )
        kernels[:, 8 - distance, :] = contribution
        kernels[:, 8 + distance, :] = contribution
    add_linear(kernels[0], [1.0, 0.0, 0.0])
    add_linear(kernels[1], [0.0, 1.0, 0.0])

    # Proline cannot donate the backbone hydrogen bond required in an alpha
    # helix and is also unfavorable inside a strand. Glycine is a weaker break.
    proline = np.zeros((1, 20))
    proline[0, AA.index("P")] = 1.0
    add(proline, 0.0, [-1.25, -0.70, 0.0])
    glycine = np.zeros((1, 20))
    glycine[0, AA.index("G")] = 1.0
    add(glycine, 0.0, [-0.15, -0.05, 0.0])

    # Modest rewards for coherent nuclei. Branched/aromatic beta formers do
    # not count as strong alpha nuclei merely because they dislike coil.
    helix_nucleus = np.array([
        1.00, 0.00, -0.20, 1.00, 0.25, -1.00, 0.25, 0.25, 0.85, 1.00,
        1.00, -0.25, -2.00, 0.85, 0.65, -0.25, 0.00, 0.00, 0.25, 0.00,
    ])
    strand_nucleus = np.array([
        -0.25, 0.50, -0.50, -0.65, 1.00, -0.80, 0.10, 1.00, -0.25, 0.40,
        0.30, -0.20, -1.80, 0.25, 0.00, -0.10, 0.65, 1.00, 1.00, 1.00,
    ])
    six_residue_span = np.array([0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5])
    add(six_residue_span[:, None] * helix_nucleus, -3.4,
        [0.16, 0.0, 0.0], "max", 3)
    add(np.tile(strand_nucleus, (5, 1)), -2.4,
        [0.0, 0.18, 0.0], "max", 3)

    # A coarse, deliberately hand-set hydrophobicity scale. Four rectified
    # projections approximate an orientation-independent alpha hydrophobic
    # moment; two detect the alternating faces of an amphipathic beta strand.
    hydrophobicity = np.array([
        0.25, 0.70, -0.80, -0.80, 1.00, 0.00, -0.10, 1.00, -0.80, 1.00,
        0.80, -0.60, -0.20, -0.60, -0.80, -0.40, 0.10, 1.00, 0.90, 0.70,
    ])
    for phase in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
        projection = np.cos(2.0 * np.pi * np.arange(-5, 6) / 3.6 + phase)
        projection -= projection.mean()
        weight = projection[:, None] * hydrophobicity
        weight[3:8, AA.index("P")] -= 1.75
        weight[3:8, AA.index("G")] -= 0.20
        add(weight, -1.8, [0.10, 0.0, 0.0], "mean", 3)

    alternating = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    alternating -= alternating.mean()
    for sign in (1.0, -1.0):
        weight = sign * alternating[:, None] * hydrophobicity
        weight[2:5, AA.index("P")] -= 0.90
        weight[2:5, AA.index("G")] -= 0.15
        add(weight, -2.3, [0.0, 0.10, 0.0], "mean", 3)

    # Classical four-position beta-turn frequencies. A positive log-product
    # above 7.5e-5 supports coil. Both central alignments cover the four turn
    # residues without imposing a directional preference at the output.
    turn_frequency = np.array([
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
    for start in (0, 1):
        weight = np.zeros((5, 20))
        weight[start:start + 4] = np.log(turn_frequency.T / 0.1)
        add(weight, -np.log(7.5e-5 / 0.1**4),
            [0.0, 0.0, 0.12], "max", 3)

    # Acid/basic pairs separated by three or four positions can stabilize an
    # alpha helix. ReLU(sum of two indicators - 1) is an exact pair detector.
    for separation in (3, 4):
        for left, right in (("DE", "KR"), ("KR", "DE")):
            weight = np.zeros((5, 20))
            for letter in left:
                weight[4 - separation, AA.index(letter)] = 1.0
            for letter in right:
                weight[4, AA.index(letter)] = 1.0
            add(weight, -1.0, [0.08, 0.0, 0.0], "max", 3)

    # A small terminal coil preference, rather than a hard end assignment:
    # several inputs are domain fragments cut from longer structured chains.
    missing_neighbors = -np.ones((5, 20))
    missing_neighbors[2] = 0.0
    add(missing_neighbors, 4.0, [0.0, 0.0, 0.16])

    return {"filters": filters, "V": np.stack(columns, axis=1), "b": intercept}
