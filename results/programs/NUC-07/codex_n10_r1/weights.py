"""Hand-written sequence priors for H3K4me3 at human promoters."""

import numpy as np


def build(features, classes):
    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean", start=0, end=None):
        weight = np.asarray(weight, dtype=float)
        if end is None:
            end = 1001 - len(weight)
        filters.append(dict(weight=weight, bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        coefficients.append(float(coefficient))

    # Exact CpG density isolates the CpG-island sequence prior.
    add([[0, 1, 0, 0], [0, 0, 1, 0]], -1, 40.0)
    # Alu elements can supply CpGs without identifying an active promoter.
    # This conserved segment tolerates four substitutions, with a graded score.
    alu = "GCCTGTAATCCCAGCACTTTGGGAGGCCGAG"
    weight = np.array([[float(base == letter) for base in "ACGT"]
                       for letter in alu]) / 5.0
    bias = -(len(alu) - 5) / 5.0
    add(weight, bias, -0.5, pool="max")
    add(weight[::-1, ::-1], bias, -0.5, pool="max")

    positive = classes.index("H3K4me3")
    negative = classes.index("no_H3K4me3")
    V = np.zeros((2, len(filters)), dtype=float)
    b = np.zeros(2, dtype=float)
    V[positive] = coefficients
    b[positive] = -1.0
    return {"filters": filters, "V": V, "b": b}
