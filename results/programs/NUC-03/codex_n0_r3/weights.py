"""A fixed, sequence-based model of human promoter architecture.

All parameters below are hand specified. There is no training, data access,
randomness, or external state in build(). Columns always mean A, C, G, T.
"""

import numpy as np


def build(features, classes):
    if tuple(classes) != ("no_promoter", "promoter"):
        raise ValueError("Expected classes: no_promoter, promoter")

    filters = []
    coefficients = []
    intercept = -2.05
    alphabet = "ACGT"
    codes = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
        "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
        "H": "ACT", "V": "ACG", "N": "ACGT",
    }
    complements = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")

    def add(weight, bias, coefficient, pool="mean", start=0, end=None):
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

    def motif(pattern, coefficient, start=0, end=None, margin=1.0,
              pool="max", importance=None):
        # A perfect match gives 1. Each mismatch subtracts its importance
        # divided by margin. ReLU discards matches below the fixed cutoff.
        # N in a consensus is a true wildcard, including for unknown input.
        if importance is None:
            importance = [1.0] * len(pattern)
        weight = np.zeros((len(pattern), 4), dtype=np.float64)
        total = 0.0
        for j, (symbol, value) in enumerate(zip(pattern, importance)):
            if symbol == "N":
                continue
            total += value
            for base in codes[symbol]:
                weight[j, alphabet.index(base)] = value / margin
        add(weight, 1.0 - total / margin, coefficient, pool, start, end)

    def both_strands(pattern, coefficient, start=0, end=None, margin=1.0):
        motif(pattern, coefficient, start, end, margin)
        reverse = pattern.translate(complements)[::-1]
        if reverse != pattern:
            motif(reverse, coefficient, start, end, margin)

    # Broad GC enrichment, with diminishing returns above 70% local GC.
    # The hinges use a whole 32-bp window, then average over the sequence.
    gc = np.array([[0.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    add(gc, 0.0, 2.0)
    gc32 = np.repeat(gc / 32.0, 32, axis=0)
    add(gc32, -0.50, 4.0)
    add(gc32, -0.70, -6.0)

    # Exact CpG counts; all 299 dinucleotide starts are covered once.
    # Greater emphasis near the TSS accommodates shorter promoter islands.
    motif("CG", 14.0, 0, 99, pool="mean")
    motif("CG", 11.0, 99, 199, pool="mean")
    motif("CG", 9.0, 199, 299, pool="mean")

    # GpC provides a modest local-composition reference for CpG enrichment.
    motif("GC", -4.0, pool="mean")

    # A weak preference for G over C downstream of an oriented TSS.
    # Bias 1 makes the signed statistic survive ReLU; remove that constant
    # in the output intercept so that the feature is exactly mean(G-C).
    add([[0.0, -1.0, 1.0, 0.0]], 1.0, 0.45, start=60, end=250)
    intercept -= 0.45

    # Transcription-oriented core elements. The TSS is approximately 50.
    motif("TATAWAWR", 1.55, 12, 32, margin=1.5)
    motif("YYANWYY", 0.40, 46, 51)
    motif("YYCTTTYY", 0.50, 46, 51, margin=1.5)
    motif("SSRCGCC", 0.15, 7, 22)

    # Promoter-associated transcription-factor motifs. Most receive small
    # bonuses because their GC/CpG content is already counted above.
    both_strands("GGGCGG", 0.38, 0, 85)          # SP1 / GC box
    both_strands("GGGCGG", 0.20, 85, 180)
    both_strands("CCGGAA", 0.32, 0, 100)         # ETS / GABP
    both_strands("GCGCATGCGC", 0.65, 0, 110, 2.0)  # NRF1
    both_strands("TTTSSCGC", 0.34, 0, 100, 1.5)  # E2F
    both_strands("CCAAT", 0.20, 0, 45)           # NF-Y
    both_strands("TGACGTCA", 0.35, 0, 100, 1.5)  # CRE
    both_strands("CACGTG", 0.28, 0, 100)         # USF / E-box
    both_strands("TGASTCA", 0.18, 0, 80)         # AP-1
    both_strands("CACCC", 0.18, 0, 80)           # KLF
    both_strands("CGCCATNTT", 0.30, 0, 110, 1.5) # YY1

    # Weak first-exon evidence. Essential GT or ATG positions cannot be
    # mismatched while retaining a positive activation.
    motif("MAGGTRAGT", 0.45, 70, 251, margin=1.5,
          importance=[0.4, 0.5, 0.7, 2.0, 2.0, 0.6, 0.6, 0.6, 0.6])
    motif("GCCRCCATGG", 0.25, 55, 271, margin=1.2,
          importance=[0.3, 0.3, 0.3, 0.7, 0.3, 0.3, 2.0, 2.0, 2.0, 0.8])

    # Alu fragments are a common source of GC-rich nonpromoter sequence.
    # Long signatures tolerate substitutions and work on either strand.
    both_strands("CCTGTAATCCCAGC", -0.95, margin=3.0)
    both_strands("TTCGAGACCAGCCTGGCCAAC", -0.85, margin=5.0)
    both_strands("GAGGTTGCAGTGAGCCGAGAT", -0.70, margin=5.0)

    # Long homopolymers and nearly perfect short tandem repeats contribute
    # little evidence for a promoter, even when their GC content is high.
    for base in alphabet:
        motif(base * 16, -0.45, margin=3.0)
    for repeat, coefficient in (
        ("AT", -0.45), ("AC", -0.35), ("AG", -0.25),
        ("CT", -0.25), ("GT", -0.35), ("CG", -0.40),
    ):
        motif(repeat * 8, coefficient, margin=2.0)

    # Count overlapping alternating-CG motifs to counter the inflated CpG
    # count of microsatellites. These are density penalties, not just hits.
    motif("CGCG", -22.0, pool="mean")
    motif("CGCGCG", -18.0, pool="mean")

    coefficients = np.asarray(coefficients, dtype=np.float64)
    return {
        "filters": filters,
        "V": np.stack((-0.5 * coefficients, 0.5 * coefficients)),
        "b": np.array([-0.5 * intercept, 0.5 * intercept], dtype=np.float64),
    }
