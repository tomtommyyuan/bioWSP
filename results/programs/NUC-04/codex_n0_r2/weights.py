import numpy as np


def build(features, classes):
    """Hand-specified TATA-promoter evidence; no training or external inputs.

    Coordinates are zero-based. Reverse-complementing the first 60 bases
    maps the plus-strand TSS at 49 to the minus-strand TSS at 10.
    """
    classes = list(classes)
    if len(classes) != 2 or set(classes) != {"no_promoter", "promoter"}:
        raise ValueError("Expected the promoter and no_promoter classes")

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, start, end, pool="max"):
        filters.append({
            "weight": np.array(weight, dtype=np.float64, copy=True),
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))

    def reverse_complement(weight):
        return weight[::-1, ::-1]

    def add_strand_pair(weight, bias, coefficient, start, end):
        """Reflect both a motif and its allowed starts within bases 0..59."""
        width = len(weight)
        add(weight, bias, coefficient, start, end)
        add(reverse_complement(weight), bias, coefficient,
            61 - width - end, 61 - width - start)

    # Approximate human background composition and deliberately coarse,
    # hand-assigned TBP preferences. These are not an empirical fitted PWM.
    # Strongest preferences spell TATAWAWR; G is tolerated at position 7,
    # and C at position 1 allows weaker CATA-like binding sites.
    background = np.array([0.29, 0.21, 0.21, 0.29])
    tata_probabilities = np.array([
        [0.06, 0.10, 0.04, 0.80],
        [0.88, 0.01, 0.02, 0.09],
        [0.02, 0.03, 0.01, 0.94],
        [0.91, 0.01, 0.02, 0.06],
        [0.68, 0.01, 0.01, 0.30],
        [0.90, 0.02, 0.03, 0.05],
        [0.56, 0.02, 0.11, 0.31],
        [0.40, 0.11, 0.40, 0.09],
    ])
    tata = np.log(tata_probabilities / background)

    # Nested pooling intervals give the usual TATA/TSS spacing a modest
    # preference while retaining sensitivity to annotation/spacing variation.
    # At plus TSS=49 these are starts -32..-24, -37..-18, and -45..-12.
    for start, end, coefficient in (
        (17, 26, 0.20),
        (12, 32, 0.65),
        (4, 38, 0.15),
    ):
        add_strand_pair(tata, -1.5, coefficient, start, end)

    # A second hinge rewards a convincing match more than several weak ones.
    for start, end in ((17, 26), (12, 32)):
        add_strand_pair(tata, -4.0, 0.10, start, end)

    # TBP sites often have less AT-rich flanks. Keep this a weak bonus:
    # an otherwise strong TATA site is still useful with AT-rich flanks.
    extended = np.zeros((12, 4), dtype=np.float64)
    extended[1:9] = tata
    extended[0] = 0.5 * np.log(
        np.array([0.17, 0.34, 0.35, 0.14]) / background
    )
    extended[9:12] = 0.5 * np.log(
        np.array([0.20, 0.30, 0.30, 0.20]) / background
    )
    add_strand_pair(extended, -2.5, 0.15, 11, 31)

    # Weak joint evidence for a TATA site followed by a pyrimidine/A start.
    # Each filter explicitly couples the same strand's TATA and initiator.
    # Distances 27..31 allow the two informative initiator positions to fit
    # within the 32-base width limit; the TSS itself may move by one base.
    pre_start = 0.5 * np.log(
        np.array([0.15, 0.35, 0.10, 0.40]) / background
    )
    at_start = 0.5 * np.log(
        np.array([0.70, 0.10, 0.10, 0.10]) / background
    )
    for distance in (27, 28, 29, 30, 31):
        joint = np.zeros((distance + 1, 4), dtype=np.float64)
        joint[:8] = tata
        joint[distance - 1] = pre_start
        joint[distance] = at_start
        start = 49 - distance
        add_strand_pair(joint, -4.0, 0.10, start - 1, start + 2)

    # An isolated, correctly placed site is more informative than many
    # TATA-like words in low-complexity sequence. Both penalties are averages
    # so an isolated real site contributes only a small subtraction.
    for motif in (tata, reverse_complement(tata)):
        add(motif, -2.0, -2.5, 0, 53, pool="mean")
        add(motif, -2.0, -4.0, 0, 293, pool="mean")

    # Modest, strand-invariant promoter-composition evidence. TATA promoters
    # need not be CpG-island promoters, so these terms must stay secondary.
    add([[0.0, 1.0, 1.0, 0.0]], 0.0, 2.0, 0, 60, pool="mean")
    add([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        -1.0, 4.0, 0, 59, pool="mean")

    # Threshold is an a-priori operating point, not calibrated on examples.
    # Center GC and CpG evidence at rough genomic background frequencies.
    score_intercept = -3.2 - 2.0 * 0.42 - 4.0 * 0.01
    coefficients = np.asarray(coefficients, dtype=np.float64)
    V = np.zeros((2, len(filters)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    positive = classes.index("promoter")
    negative = classes.index("no_promoter")
    V[positive] = 0.5 * coefficients
    V[negative] = -0.5 * coefficients
    b[positive] = 0.5 * score_intercept
    b[negative] = -0.5 * score_intercept
    return {"filters": filters, "V": V, "b": b}
