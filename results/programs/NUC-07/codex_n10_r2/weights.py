"""Hand-specified sequence priors for promoter-associated H3K4me3."""

import numpy as np


def build(features, classes):
    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean", start=0, end=None):
        weight = np.asarray(weight, dtype=np.float64)
        if end is None:
            end = 1001 - len(weight)
        filters.append({"weight": weight, "bias": float(bias),
                        "pool": pool, "start": int(start), "end": int(end)})
        coefficients.append(float(coefficient))

    # An exact CpG match has activation one; all other dinucleotides zero.
    cpg = [[0, 1, 0, 0], [0, 0, 1, 0]]
    add(cpg, -1, 30.0)

    # GC fraction and the excess above 62.5% GC in short local windows.
    add([[0, 1, 1, 0]], 0, 0.6)
    gc32 = np.tile([0, 1 / 32, 1 / 32, 0], (32, 1))
    add(gc32, -0.625, 1.75)

    # Nearby CpG pairs distinguish a local island from dispersed CpGs.
    for gap in range(2, 31):
        pair = np.zeros((gap + 2, 4), dtype=np.float64)
        pair[0, 1] = pair[gap, 1] = 1
        pair[1, 2] = pair[gap + 1, 2] = 1
        add(pair, -3, 8.0)

    # CpG-rich Alu repeats are often methylated rather than active promoters.
    # Use two conserved segments, on both strands, allowing limited divergence.
    complement = str.maketrans("ACGT", "TGCA")
    for sequence in ("CCTGTAATCCCAGCACTTTGGGAGGCCGAGGC",
                     "GAGGCTGAGGCAGGAGAATCGCTTGAACCCGG"):
        for motif in (sequence, sequence.translate(complement)[::-1]):
            weight = np.zeros((len(motif), 4), dtype=np.float64)
            for j, base in enumerate(motif):
                weight[j, "ACGT".index(base)] = 1 / (0.2 * len(motif))
            add(weight, -4.0, -0.25, pool="max")

    v = np.zeros((2, len(filters)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    positive = list(classes).index("H3K4me3")
    v[positive] = coefficients
    b[positive] = -1.1
    return {"filters": filters, "V": v, "b": b}
