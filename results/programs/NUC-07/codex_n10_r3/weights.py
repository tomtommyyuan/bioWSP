"""Hand-designed sequence evidence for H3K4me3-marked human promoters."""

import numpy as np


def build(features, classes):
    """Return fixed filters; no data access or parameter estimation is used."""
    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean", region=None):
        weight = np.asarray(weight, dtype=np.float64)
        width = len(weight)
        start, end = (0, 1001 - width) if region is None else region
        filters.append(dict(weight=weight, bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        coefficients.append(float(coefficient))

    def motif(sequence, coefficient, pool="mean", region=None):
        weight = np.zeros((len(sequence), 4))
        for j, base in enumerate(sequence):
            weight[j, "ACGT".index(base)] = 1.0
        add(weight, 1.0 - len(sequence), coefficient, pool, region)

    # CpG islands escape the usual genomic depletion of CpG. CpG counts are
    # intrinsically invariant to the strand of the promoter.
    # Average over the entire window because a promoter island need not
    # coincide with the midpoint of an H3K4me3-marked nucleosome peak.
    motif("CG", 30.0)

    # Two CpGs within 32 bases provide evidence for a local CpG cluster.
    # Intervening bases carry zero weight. ReLU fires only if all four
    # specified bases match. Include each possible nonoverlapping spacing.
    for distance in range(2, 31):
        weight = np.zeros((distance + 2, 4))
        weight[0, 1] = weight[distance, 1] = 1.0
        weight[1, 2] = weight[distance + 1, 2] = 1.0
        add(weight, -3.0, 6.0)

    # A CpG in locally GC-rich DNA supports a promoter-island interpretation.
    # The two large central weights gate the GC response on an exact CpG.
    # Difference of hinges caps the GC bonus at a local GC fraction of 75%.
    context = np.tile([0, 1 / 32, 1 / 32, 0], (32, 1))
    context[15, 1] += 1.0
    context[16, 2] += 1.0
    add(context, -2.50, 40.0)
    add(context, -2.75, -40.0)

    v = np.zeros((2, len(filters)), dtype=np.float64)
    v[1] = coefficients
    return {"filters": filters, "V": v, "b": np.array([0.0, -0.6])}
