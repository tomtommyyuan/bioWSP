import numpy as np


def build(features, classes):
    """A fixed, strand-symmetric promoter prior; no training or data access.

    All constants below are hand chosen. Mean pooling measures abundance;
    max pooling lets a single localized promoter motif contribute. Motifs
    have deliberately smaller effects than CpG/GC composition.
    """
    labels = list(classes)
    if len(labels) != 2 or set(labels) != {"no_H3K4me3", "H3K4me3"}:
        raise ValueError("Expected the two H3K4me3 class names")

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean", margin=0):
        weight = np.asarray(weight, dtype=np.float64)
        filters.append(
            {
                "weight": weight,
                "bias": float(bias),
                "pool": pool,
                "start": int(margin),
                "end": int(1001 - len(weight) - margin),
            }
        )
        coefficients.append(float(coefficient))

    # Global GC abundance and CpG abundance. The weak central preference is
    # symmetric, since neither gene orientation nor TSS position is known.
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    cpg = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    add(gc, 0.0, 1.5)
    add(cpg, -1.0, 30.0)
    add(cpg, -1.0, 8.0, margin=200)

    # A small correction for adjacent GC bases discounts the CpGs expected
    # merely from high GC content. This is a linear proxy, not a CpG O/E ratio.
    add(np.repeat(gc, 2, axis=0), -1.0, -1.5)

    # Sliding 32-base GC fractions above 50%: island extent and focal density.
    gc32 = np.repeat(gc / 32.0, 32, axis=0)
    add(gc32, -0.5, 5.0)
    add(gc32, -0.5, 1.2, pool="max")
    add(gc32, -0.5, 1.5, margin=200)

    # A CpG in the middle of a GC-rich neighborhood. The gate is exactly zero
    # unless both central bases match CG; then it is max(flanking_GC - .5, 0).
    contextual_cpg = np.repeat(gc / 30.0, 32, axis=0)
    contextual_cpg[15] = cpg[0]
    contextual_cpg[16] = cpg[1]
    add(contextual_cpg, -2.5, 24.0)
    add(contextual_cpg, -2.5, 0.6, pool="max")

    # Two nearby CpGs measure clustering without assuming a periodic spacing.
    # Each filter returns exactly one for a matching pair and zero otherwise.
    for distance in (2, 3, 4, 5, 6, 8, 10, 12, 16, 24):
        pair = np.zeros((distance + 2, 4), dtype=np.float64)
        pair[:2] = cpg
        pair[distance : distance + 2] = cpg
        add(pair, -3.0, 6.0)

    alphabet = "ACGT"
    iupac = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
        "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
        "H": "ACT", "V": "ACG", "N": "ACGT",
    }

    def motif(sequence, coefficient, pool="max", slack=1.0):
        # An exact match has activation 1. Each mismatched informative base
        # costs 1/slack. N positions are ignored, including in the threshold.
        weight = np.zeros((len(sequence), 4), dtype=np.float64)
        informative = 0
        for j, symbol in enumerate(sequence):
            if symbol == "N":
                continue
            informative += 1
            for base in iupac[symbol]:
                weight[j, alphabet.index(base)] = 1.0 / slack
        bias = 1.0 - informative / slack
        add(weight, bias, coefficient, pool=pool)
        reverse_complement = weight[::-1, ::-1].copy()
        if not np.array_equal(weight, reverse_complement):
            add(reverse_complement, bias, coefficient, pool=pool)

    # GC boxes (SP/KLF) are useful as counts as well as longer, stronger sites.
    motif("GGGCGG", 100.0, pool="mean")
    motif("GGGGCGGGG", 0.20, slack=2.0)

    # Promoter-associated factors. Reverse complements get identical weights;
    # palindromic motifs need only one filter. These are consensus heuristics,
    # not fitted PWMs or assertions that a transcription factor is bound.
    motif("CCGGAAGT", 0.22, slack=1.5)       # ETS / GABPA
    motif("GCGCATGCGC", 0.32, slack=2.0)    # NRF1
    motif("TTTSSCGC", 0.18, slack=1.5)      # E2F
    motif("CGCCATNTT", 0.14, slack=1.5)     # YY1
    motif("CCAAT", 25.0, pool="mean")      # NF-Y; small effect per site
    motif("TGACGTCA", 0.18)                # CREB / ATF
    motif("CACGTG", 0.12)                  # MYC / MAX / USF E-box
    motif("TATAWAAR", 0.10)                # modest CpG-poor promoter evidence

    # Penalize long homopolymers rather than ordinary G-rich promoter motifs.
    motif("AAAAAAAAAAAA", -10.0, pool="mean")
    motif("CCCCCCCCCCCC", -8.0, pool="mean")

    # Conserved Alu-arm segments: a modest correction for GC-rich repeat DNA.
    # Up to four substitutions have nonzero activation; an exact match is 1.
    motif("GTGGCTCACGCCTGTAATCCCAGCA", -0.35, slack=5.0)
    motif("GAGGCTGAGGCAGGAGAATCGCTTG", -0.35, slack=5.0)

    positive = labels.index("H3K4me3")
    V = np.zeros((2, len(filters)), dtype=np.float64)
    V[positive] = coefficients
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -2.8  # Hand-set operating threshold; AUROC ignores this offset.
    return {"filters": filters, "V": V, "b": b}
