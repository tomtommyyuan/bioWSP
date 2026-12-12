"""Handwritten, strand-symmetric splice-acceptor motif model."""

import numpy as np


def build(features, classes):
    if list(classes) != ["no_acceptor", "acceptor"]:
        raise ValueError("Unexpected class order")

    filters = []
    coefficients = []
    # Strand-specific boundary coordinates account for endpoint conventions:
    # forward exon begins at 300; reverse-strand intron begins at 301.
    forward_junction, reverse_junction = 300, 301

    def paired(weight, bias, coefficient, g_index):
        weight = np.asarray(weight, dtype=float)
        width = len(weight)
        start = forward_junction - 1 - g_index
        end = start + 1
        filters.append(dict(weight=weight, bias=float(bias), pool="max",
                            start=start, end=end))
        coefficients.append(coefficient)
        filters.append(dict(weight=weight[::-1, :][:, [3, 2, 1, 0]].copy(),
                            bias=float(bias), pool="max",
                            start=reverse_junction - (width - 1 - g_index),
                            end=reverse_junction - (width - 1 - g_index) + 1))
        coefficients.append(coefficient)

    def gate(width, g_index):
        weight = np.zeros((width, 4), dtype=float)
        weight[g_index - 1, 0] = 40.0
        weight[g_index, 2] = 40.0
        return weight

    # Exact terminal AG is required by almost all major-spliceosome introns.
    paired([[1, 0, 0, 0], [0, 0, 1, 0]], -1, 4.0, 1)
    # Count presence on either strand once when both central motifs coexist.
    both = np.zeros((5, 4), dtype=float)
    both[0, 0] = both[1, 2] = both[3, 1] = both[4, 3] = 1.0
    filters.append(dict(weight=both, bias=-3.0, pool="max", start=298, end=299))
    coefficients.append(-4.0)

    # Approximate acceptor PWM: broad polypyrimidine tract, YAG, then exon.
    # Frequencies encode biological expectations, not estimated observations.
    weight = gate(32, 28)
    for j in range(26):
        if j < 8:
            frequency = [0.20, 0.28, 0.17, 0.35]
        elif j < 17:
            frequency = [0.14, 0.31, 0.11, 0.44]
        else:
            frequency = [0.12, 0.32, 0.08, 0.48]
        weight[j] = np.log(np.asarray(frequency) / 0.25)
    weight[26] = np.log(np.asarray([0.08, 0.62, 0.08, 0.22]) / 0.25)
    weight[29] = np.log(np.asarray([0.25, 0.16, 0.45, 0.14]) / 0.25)
    weight[30] = np.log(np.asarray([0.25, 0.22, 0.28, 0.25]) / 0.25)
    paired(weight, -80.0 + 3.0, 1.0, 28)
    # Weak tract evidence remains available for rare noncanonical acceptors.
    soft_weight = weight.copy()
    soft_weight[27:29] = 0.0
    paired(soft_weight, 3.0, 0.10, 28)

    # Short consensus supplies evidence for acceptors with weak/short tracts.
    weight = gate(7, 4)
    weight[0] = [-0.25, 0.2, -0.4, 0.45]
    weight[1] = [-0.35, 0.3, -0.6, 0.55]
    weight[2] = [-0.8, 1.0, -0.8, 0.15]
    weight[5] = [0.0, -0.25, 0.6, -0.3]
    paired(weight, -80.0 + 1.0, 0.6, 4)

    # The intron-to-exon composition change distinguishes a tract boundary
    # from a pyrimidine-rich region that simply happens to contain AG.
    weight = gate(32, 16)
    weight[:15] = [-0.20, 0.20, -0.20, 0.20]
    weight[17:] = [0.20, -0.20, 0.20, -0.20]
    paired(weight, -80.0, 0.5, 16)

    # The interval between branch point and used acceptor is usually AG-poor.
    # These conjunctions penalize a competing AG only if the central AG exists.
    for distance in range(4, 23):
        width = distance + 2
        weight = np.zeros((width, 4), dtype=float)
        weight[0, 0] = weight[1, 2] = 1.0
        weight[-2, 0] = weight[-1, 2] = 1.0
        penalty = -0.8 if distance <= 12 else -0.4
        paired(weight, -3.0, penalty, width - 1)

    # Degenerate mammalian branch-point consensus YNYTRAY, with the branch A
    # 18--45 bases before the exon. This is deliberately very weak evidence:
    # real human branch points are diverse and the sequence alone is noisy.
    frequency = np.asarray([
        [0.10, 0.40, 0.10, 0.40],
        [0.25, 0.25, 0.25, 0.25],
        [0.10, 0.40, 0.10, 0.40],
        [0.08, 0.08, 0.04, 0.80],
        [0.40, 0.10, 0.40, 0.10],
        [0.85, 0.05, 0.05, 0.05],
        [0.10, 0.40, 0.10, 0.40],
    ])
    weight = np.log(frequency / 0.25)
    filters.append(dict(weight=weight, bias=-3.0, pool="max", start=250, end=278))
    coefficients.append(0.15)
    filters.append(dict(weight=weight[::-1, :][:, [3, 2, 1, 0]].copy(),
                        bias=-3.0, pool="max", start=317, end=345))
    coefficients.append(0.15)

    v = np.zeros((2, len(filters)), dtype=float)
    v[1] = coefficients
    return dict(filters=filters, V=v, b=np.asarray([0.0, -6.0]))
