"""Hand-specified sequence priors for H3K4me3 in human K562 cells.

No learned parameters, reference sequences, external state, or randomness are
used.  Mean-pooled exact word detectors count occurrences per valid start;
max-pooled motif detectors provide small, saturating pieces of evidence.
"""

import numpy as np


_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
    "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
    "H": "ACT", "V": "ACG", "N": "ACGT",
}
_BASE_INDEX = {base: index for index, base in enumerate("ACGT")}


def build(features, classes):
    """Return a deterministic, one-layer convolutional classifier.

    All coefficients below are biological priors chosen by hand.  Neither
    features nor any measured examples are used to estimate parameters.
    """
    if len(classes) != 2 or set(classes) != {"no_H3K4me3", "H3K4me3"}:
        raise ValueError("Expected the two H3K4me3 task classes")

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean"):
        weight = np.asarray(weight, dtype=np.float64)
        filters.append({
            "weight": weight,
            "bias": float(bias),
            "pool": pool,
            "start": 0,
            "end": 1001 - weight.shape[0],
        })
        coefficients.append(float(coefficient))

    def word_weight(word, mismatches=0):
        # Exact matches produce 1.  With one tolerated mismatch, one mismatch
        # produces 1/2 and two produce 0.  N positions impose no constraint.
        scale = 1.0 / (mismatches + 1)
        weight = np.zeros((len(word), 4), dtype=np.float64)
        constrained = 0
        for position, symbol in enumerate(word):
            if symbol == "N":
                continue
            constrained += 1
            for base in _IUPAC[symbol]:
                weight[position, _BASE_INDEX[base]] = scale
        return weight, 1.0 - constrained * scale

    def motif(word, coefficient, pool="max", mismatches=0):
        weight, bias = word_weight(word, mismatches)
        add(weight, bias, coefficient, pool)
        reverse_complement = weight[::-1, ::-1].copy()
        # A self-complementary site needs only one detector.
        if not np.array_equal(weight, reverse_complement):
            add(reverse_complement, bias, coefficient, pool)

    # CpG islands are the principal sequence correlate of marked promoters.
    # The dinucleotide filter is an exact AND: only C followed by G is active.
    add([[0.0, 1.0, 1.0, 0.0]], 0.0, 2.0)
    cpg_weight, cpg_bias = word_weight("CG")
    add(cpg_weight, cpg_bias, 24.0)

    # Soft measures of the amount of locally GC-rich sequence.  Mean pooling
    # makes an extended region count more than a single extreme short tract.
    gc_weight = np.zeros((32, 4), dtype=np.float64)
    gc_weight[:, 1:3] = 1.0 / 32.0
    add(gc_weight.copy(), -0.5, 4.0)
    add(gc_weight.copy(), -0.625, 2.0)

    # Two intact CpGs at several separations capture clustering.  Every filter
    # has exactly four constrained bases, so GC without CpG cannot activate it.
    # These patterns are individually reverse-complement symmetric.
    for distance in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 18, 24, 30):
        pair_weight = np.zeros((distance + 2, 4), dtype=np.float64)
        pair_weight[0, 1] = 1.0
        pair_weight[1, 2] = 1.0
        pair_weight[distance, 1] = 1.0
        pair_weight[distance + 1, 2] = 1.0
        add(pair_weight, -3.0, 6.0)

    # Colocalize a CpG with GC-rich flanks.  A missing seed base costs 2,
    # exceeding the maximum possible flanking contribution of 1.
    seed_weight = np.zeros((32, 4), dtype=np.float64)
    seed_weight[:, 1:3] = 1.0 / 30.0
    seed_weight[15:17, :] = 0.0
    seed_weight[15, 1] = 2.0
    seed_weight[16, 2] = 2.0
    add(seed_weight.copy(), -4.5, 16.0)
    add(seed_weight.copy(), -4.625, 8.0)

    # Promoter-associated transcription-factor and core-promoter consensuses.
    # These are deliberately weaker than the island/composition evidence.
    # SP1 counts sites; other motifs saturate after a good site on each strand.
    motif("GGGCGG", 50.0, pool="mean")              # SP1 GC box
    motif("GGGTGGG", 0.10)                         # KLF-like GC box
    motif("CCGGAARY", 0.20)                        # ETS / GABP
    motif("YGCGCAYGCGCR", 0.22, mismatches=1)       # NRF1
    motif("CGCCATNTT", 0.16, mismatches=1)         # YY1
    motif("RRCCAATSA", 0.12)                       # NF-Y / CCAAT box
    motif("TGACGTCA", 0.14)                        # CREB; palindromic
    motif("CACGTG", 0.10)                          # USF / E-box; palindromic
    motif("TTTSSCGC", 0.14)                        # E2F
    motif("TATAWAAR", 0.08)                        # TATA box
    motif("SSRCGCC", 0.08)                         # TFIIB recognition element
    motif("GGGAGGG", 0.08)                         # MAZ-like purine-rich box
    motif("GCGGGGGCG", 0.10)                       # EGR-like GC-rich box

    # Alu repeats can have high GC/CpG without being active promoters.
    # Use long, recognizable signatures and small penalties, since an active
    # promoter window may also contain an Alu.  One mismatch gives half credit.
    motif("GTAATCCCAGCACTTT", -0.20, mismatches=1)
    motif("GAGGTCAGGAGTTC", -0.15, mismatches=1)

    # Symmetric logits give the hand-written linear score exactly.  The
    # intercept is a heuristic decision threshold, not a fitted calibration;
    # changing it would leave AUROC unchanged.
    coefficients = np.asarray(coefficients, dtype=np.float64)
    positive = classes.index("H3K4me3")
    negative = classes.index("no_H3K4me3")
    V = np.zeros((2, len(filters)), dtype=np.float64)
    V[positive] = 0.5 * coefficients
    V[negative] = -0.5 * coefficients
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -0.85
    b[negative] = 0.85
    return {"filters": filters, "V": V, "b": b}
