"""Hand-specified splice-acceptor features; no data access or fitting."""

import numpy as np


def build(features, classes):
    filters = []
    coefficients = []

    def add_pair(weight, bias, start, end, coefficient, pool="max"):
        weight = np.asarray(weight, dtype=float)
        width = len(weight)
        filters.append(dict(weight=weight, bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        coefficients.append(float(coefficient))
        filters.append(dict(weight=weight[::-1, ::-1].copy(), bias=float(bias),
                            pool=pool, start=602-width-end,
                            end=602-width-start))
        coefficients.append(float(coefficient))

    # The centered base is the first exonic nucleotide in gene direction.
    # Reflection about base 300 gives the reverse-strand coordinates.
    def acceptor_feature(upstream, downstream, motif, bias, coefficient):
        weight = np.zeros((upstream + downstream, 4), dtype=float)
        for offset, values in motif.items():
            weight[upstream + offset] = values
        add_pair(weight, bias, 300-upstream, 301-upstream, coefficient)

    # Canonical AG: one wrong base cannot activate this feature.
    acceptor_feature(2, 0, {-2: [1, 0, 0, 0], -1: [0, 0, 1, 0]},
                     -1.5, 8.0)

    # YAG, with a preference for C at -3.
    acceptor_feature(3, 0, {-3: [0, 1, 0, 1], -2: [1, 0, 0, 0],
                           -1: [0, 0, 1, 0]}, -2.5, 2.0)
    acceptor_feature(3, 0, {-3: [0, 1, 0, 0], -2: [1, 0, 0, 0],
                           -1: [0, 0, 1, 0]}, -2.5, 1.0)

    # The first exon base is often a purine, especially G.
    acceptor_feature(2, 1, {-2: [1, 0, 0, 0], -1: [0, 0, 1, 0],
                           0: [1, 0, 1, 0]}, -2.5, 1.0)
    acceptor_feature(2, 1, {-2: [1, 0, 0, 0], -1: [0, 0, 1, 0],
                           0: [0, 0, 1, 0]}, -2.5, 1.0)

    # Graded polypyrimidine-tract evidence is gated by the same AG.
    # A full tract cannot compensate for a missing core nucleotide.
    for lo, hi, threshold, coefficient in [
            (-18, -3, 0.45, 0.40),
            (-18, -3, 0.70, 0.30),
            (-10, -3, 0.40, 0.35),
            (-28, -12, 0.50, 0.15)]:
        length = hi-lo
        gate = float(length)
        motif = {offset: [0, 1, 0, 1] for offset in range(lo, hi)}
        motif[-2] = [gate, 0, 0, 0]
        motif[-1] = [0, 0, gate, 0]
        acceptor_feature(-lo, 0, motif, -2*gate-threshold*length, coefficient)

    # Guanine is particularly disfavored in the tract. This supplies
    # continuous evidence even when a tract includes a few adenines.
    motif = {offset: [1, 1, 0, 1] for offset in range(-18, -3)}
    motif[-2] = [15, 0, 0, 0]
    motif[-1] = [0, 0, 15, 0]
    acceptor_feature(18, 0, motif, -40.5, 0.30)

    # A position-specific likelihood motif distinguishes the strong
    # proximal pyrimidine tract from the relatively unconstrained -4 base.
    # These are hand estimates of the human acceptor consensus, not fitted
    # frequencies. Background composition is the usual AT-rich genome.
    background = np.array([0.30, 0.20, 0.20, 0.30])
    motif = {}
    for offset in range(-20, -2):
        if offset <= -16:
            frequencies = [0.17, 0.28, 0.14, 0.41]
        elif offset <= -11:
            frequencies = [0.13, 0.30, 0.10, 0.47]
        elif offset <= -5:
            frequencies = [0.10, 0.34, 0.06, 0.50]
        elif offset == -4:
            frequencies = [0.25, 0.25, 0.20, 0.30]
        else:
            frequencies = [0.05, 0.65, 0.02, 0.28]
        motif[offset] = np.log(np.asarray(frequencies) / background)
    motif[0] = np.log(np.array([0.25, 0.13, 0.50, 0.12]) / background)
    # Choose a gate larger than the largest possible context activation.
    # Thus no context can rescue a missing A or G in the core.
    gate = 5.0 + sum(max(0.0, float(np.max(row))) for row in motif.values())
    motif[-2] = [gate, 0, 0, 0]
    motif[-1] = [0, 0, gate, 0]
    acceptor_feature(20, 1, motif, 4.0-2*gate, 0.50)

    # Weak context-only support breaks ties among windows without the
    # canonical core, accommodating rare noncanonical acceptors.
    motif[-2] = [0, 0, 0, 0]
    motif[-1] = [0, 0, 0, 0]
    acceptor_feature(20, 1, motif, 4.0, 0.02)

    # Between the branch point and the acceptor, additional AGs are
    # depleted: a preceding AG can compete as the selected splice site.
    # Require both the preceding dinucleotide and the central AG before
    # applying this modest penalty, preserving strand-specific evidence.
    for offset in range(-20, -3):
        motif = {offset: [1, 0, 0, 0], offset+1: [0, 0, 1, 0],
                 -2: [1, 0, 0, 0], -1: [0, 0, 1, 0]}
        acceptor_feature(-offset, 0, motif, -3.5, -1.5)

    # The two orientations are alternatives. If both central cores occur
    # (AGNCT), count the four-point canonical-core bonus only once.
    # This motif is itself symmetric around the central nucleotide.
    both_cores = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0],
                           [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    filters.append(dict(weight=both_cores, bias=-3.5, pool="max",
                        start=298, end=299))
    coefficients.append(-8.0)

    v = np.zeros((2, len(filters)), dtype=float)
    positive = list(classes).index("acceptor")
    negative = list(classes).index("no_acceptor")
    v[positive] = coefficients
    b = np.zeros(2, dtype=float)
    b[positive] = -6.5
    return {"filters": filters, "V": v, "b": b}
