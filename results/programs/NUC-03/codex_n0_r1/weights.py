"""Hand-written, untrained sequence features for human promoter recognition."""

import numpy as np


def build(features, classes):
    """Return a deterministic one-layer CNN; no data or external state is used."""
    labels = list(classes)
    if len(labels) != 2 or set(labels) != {"no_promoter", "promoter"}:
        raise ValueError("Expected the no_promoter and promoter classes")

    filters = []
    coefficients = []
    bases = "ACGT"
    iupac = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "R": "AG", "Y": "CT", "W": "AT", "S": "CG",
        "N": "ACGT",
    }

    def add(weight, bias, coefficient, start=0, end=None, pool="mean"):
        weight = np.asarray(weight, dtype=np.float64)
        if end is None:
            end = 301 - len(weight)
        filters.append({
            "weight": weight,
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))

    def motif(consensus, coefficient, tolerance=3.0, start=0, end=None):
        # A specific base contributes two bits; a two-base choice contributes
        # one. N contributes nothing. A perfect match activates to 1, and a
        # mismatch loses its information content divided by tolerance.
        # These are consensus scores, not estimated binding probabilities.
        weight = np.zeros((len(consensus), 4), dtype=np.float64)
        information = 0.0
        for j, symbol in enumerate(consensus):
            allowed = iupac[symbol]
            bits = float(np.log2(4.0 / len(allowed)))
            information += bits
            for base in allowed:
                weight[j, bases.index(base)] = bits / tolerance
        add(weight, -(information - tolerance) / tolerance, coefficient,
            start=start, end=end, pool="max")

    def reverse_complement(sequence):
        complement = {"A": "T", "C": "G", "G": "C", "T": "A"}
        return "".join(complement[base] for base in reversed(sequence))

    def both_strands(sequence, coefficient, tolerance=3.0, start=0, end=None):
        motif(sequence, coefficient, tolerance, start, end)
        reverse = reverse_complement(sequence)
        if reverse != sequence:
            motif(reverse, coefficient, tolerance, start, end)

    # Broad CpG islands are the principal prior for human promoters.
    # Exact CG counts: ReLU(1[C] + 1[G] - 1) is one only for a CpG.
    add([[0.0, 1.0, 1.0, 0.0]], 0.0, 2.8)
    cg = [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    add(cg, -1.0, 32.0)
    add(cg, -1.0, 12.0, start=0, end=99)
    add(cg, -1.0, 6.0, start=100, end=199)

    # A bounded reward for locally sustained GC content. The two filters
    # together give 2 * mean(clip(local_GC - .5, 0, .2)).
    local_gc = np.tile([0.0, 1.0 / 32.0, 1.0 / 32.0, 0.0], (32, 1))
    add(local_gc, -0.5, 2.0)
    add(local_gc, -0.7, -2.0)

    # A small preference for G-rich sequence on the transcribed orientation
    # downstream of the start, as can occur in promoter-associated GC skew.
    add([[0.0, 0.0, 1.0, 0.0]], 0.0, 0.8, start=50, end=250)
    add([[0.0, 1.0, 0.0, 0.0]], 0.0, -0.8, start=50, end=250)

    # With the TSS near index 50, the TATA box should start around index 20.
    # Nested pools give a strong central reward and weaker positional slack.
    motif("TATAWAWR", 1.6, tolerance=4.0, start=18, end=27)
    motif("TATAWAWR", 0.65, tolerance=4.0, start=13, end=33)

    # Initiator and TCT signals are weak auxiliary evidence, since these
    # short motifs are neither universal nor specific on their own.
    motif("YYANWYY", 0.2, tolerance=1.5, start=48, end=49)
    motif("YYANWYY", 0.2, tolerance=1.5, start=46, end=53)
    motif("YYCTTTYY", 0.5, tolerance=3.0, start=45, end=53)

    # Common promoter-associated binding sequences. Max pooling caps each
    # contribution, preventing repeated sites from dominating CpG evidence.
    both_strands("GGGCGG", 0.3, tolerance=2.0, start=0, end=120)
    both_strands("GCGCATGCGC", 0.35, start=0, end=130)
    both_strands("CCGGAAGT", 0.3, start=0, end=120)
    both_strands("TGACGTCA", 0.25, start=0, end=120)
    both_strands("CACGTG", 0.15, tolerance=2.0, start=0, end=120)
    motif("GCCATNTT", 0.25, start=20, end=100)
    motif("AANATGGC", 0.25, start=20, end=100)

    # Alu-derived sequence can be GC/CpG-rich without being a promoter.
    # Two long, recognizable consensus segments provide bounded penalties;
    # ordinary GC-rich sequence will not match these long patterns.
    both_strands("GGCCGGGCGCGGTGGCTCACGCCT", -1.8, tolerance=10.0)
    both_strands("GTAATCCCAGCACTTTGGGAGG", -1.8, tolerance=10.0)

    # Modest penalties for long poly(A/T) and microsatellite runs, with a
    # stronger correction for a pure CpG repeat that inflates CpG counts.
    both_strands("AAAAAAAAAAAA", -0.25, tolerance=4.0)
    both_strands("ACACACACACACACAC", -0.3, tolerance=4.0)
    motif("ATATATATATATATAT", -0.2, tolerance=4.0)
    motif("CGCGCGCGCGCGCGCG", -2.0, tolerance=4.0)

    # The offset is a hand-set decision threshold, not a fitted calibration.
    # It has no effect on AUROC. Rows follow the supplied class ordering.
    score_weights = np.asarray(coefficients, dtype=np.float64)
    V = np.zeros((2, len(filters)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    V[labels.index("promoter")] = score_weights
    b[labels.index("promoter")] = -3.05
    return {"filters": filters, "V": V, "b": b}
