"""Hand-written, position-aware human TATA promoter detector.

All probabilities, thresholds, and coefficients below are fixed biological
priors. There is no fitting, file access, or dependence on test examples.
Coordinates are zero-based; pooling intervals have an exclusive right end.
"""

import numpy as np


def build(features, classes):
    if len(classes) != 2 or set(classes) != {"no_promoter", "promoter"}:
        raise ValueError("Expected the no_promoter and promoter classes")

    filters = []
    coefficients = []
    complement = np.array([3, 2, 1, 0])

    def add(weight, bias, start, end, coefficient, pool="max"):
        filters.append({
            "weight": np.asarray(weight, dtype=np.float64).copy(),
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))

    def both_strands(weight, bias, start, end, coefficient):
        """Reflect the 60-base annotated promoter, not the whole window.

        A plus-strand feature beginning at t with width w begins at
        60 - w - t in the corresponding minus-strand promoter.
        """
        width = len(weight)
        add(weight, bias, start, end, coefficient)
        add(weight[::-1, :][:, complement], bias,
            61 - width - end, 61 - width - start, coefficient)

    # A mildly AT-rich genomic background keeps an AT-rich word from gaining
    # quite as much evidence as it would against a uniform background.
    background = np.array([0.30, 0.20, 0.20, 0.30])

    # A hand-specified approximation to TBP recognition: TATAWAWR. The first
    # four positions are most constrained; the last positions are flexible.
    # These are deliberately specified priors, not a fitted or downloaded PWM.
    tata_probabilities = np.array([
        [0.060, 0.040, 0.030, 0.870],
        [0.910, 0.025, 0.025, 0.040],
        [0.025, 0.025, 0.025, 0.925],
        [0.910, 0.025, 0.025, 0.040],
        [0.570, 0.025, 0.025, 0.380],
        [0.870, 0.025, 0.035, 0.070],
        [0.570, 0.025, 0.075, 0.330],
        [0.440, 0.060, 0.400, 0.100],
    ])
    tata = np.log(tata_probabilities / background)

    # Nested pooling intervals express a soft positional prior. With the plus
    # TSS at 49, a TATA start near 18-20 is especially plausible. Mirroring
    # places its reverse complement near 32-34 for the minus TSS at 10.
    for start, end, coefficient in (
        (10, 31, 0.32),
        (15, 25, 0.40),
        (17, 22, 0.20),
    ):
        both_strands(tata, -3.0, start, end, coefficient)

    # A second hinge gives a small additional reward to very strong matches.
    both_strands(tata, -5.4, 13, 28, 0.16)

    # A weak six-base core channel preserves evidence when the less conserved
    # final two bases of the longer motif are unfavorable.
    both_strands(tata[:6], -3.25, 10, 31, 0.055)
    both_strands(tata[:6], -3.25, 15, 25, 0.095)

    # Initiation commonly occurs at a purine, especially A, after pyrimidines.
    # These three columns describe TSS-2, TSS-1, and TSS respectively.
    initiation = np.log(np.array([
        [0.15, 0.38, 0.12, 0.35],
        [0.08, 0.52, 0.08, 0.32],
        [0.68, 0.04, 0.24, 0.04],
    ]) / background)

    # Sparse, 32-base filters connect a TATA box to an initiation signal.
    # The intervening bases have zero weight. Only spacings that fit within
    # the mandated receptive field are used; the main motif channels cover
    # longer spacings. Each filter allows a one-base displacement of the TSS.
    for distance in (26, 27, 28, 29, 30, 31):
        paired = np.zeros((32, 4), dtype=np.float64)
        paired[:8] = tata
        paired[distance - 2:distance + 1] = 0.55 * initiation
        both_strands(paired, -4.6, 48 - distance, 51 - distance, 0.07)

    # A weak standalone initiator prior, aligned to the annotated TSS. The
    # fourth column is unconstrained, so it contributes zero log odds.
    initiator = np.log(np.array([
        [0.15, 0.35, 0.15, 0.35],
        [0.08, 0.50, 0.08, 0.34],
        [0.68, 0.04, 0.24, 0.04],
        [0.30, 0.20, 0.20, 0.30],
        [0.40, 0.10, 0.10, 0.40],
        [0.15, 0.35, 0.15, 0.35],
        [0.15, 0.35, 0.15, 0.35],
    ]) / background)
    both_strands(initiator, -1.1, 47, 48, 0.09)

    # Composition is supporting evidence only. TATA promoters need not be
    # CpG-island promoters, so neither GC nor CpG enrichment is required.
    # Width-one mean pooling measures GC fraction exactly for known bases.
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    add(gc, 0.0, 0, 60, 0.8, pool="mean")
    add(gc, 0.0, 60, 300, 0.6, pool="mean")

    # ReLU makes this feature exactly one for CG and zero for other pairs.
    cpg = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0]])
    add(cpg, -1.0, 0, 59, 1.4, pool="mean")
    add(cpg, -1.0, 60, 299, 0.8, pool="mean")

    # Numerous TATA-like words throughout the remaining sequence suggest
    # general sequence composition/repeats rather than precise localization.
    add(tata, -3.0, 60, 293, -0.65, pool="mean")
    add(tata[::-1, :][:, complement], -3.0,
        60, 293, -0.65, pool="mean")

    # Mild penalties for long, almost uninterrupted A/T or alternating-AT
    # tracts in the promoter region. An ordinary eight-base TATA box alone
    # cannot activate these 16-base repeat detectors.
    for repeat in ("A" * 16, "T" * 16, "AT" * 8, "TA" * 8):
        weight = np.zeros((16, 4), dtype=np.float64)
        for position, base in enumerate(repeat):
            weight[position, "ACGT".index(base)] = 1.0
        add(weight, -14.0, 0, 45, -0.16)

    # The intercept is a hand-set operating point, not an empirical
    # calibration. It does not affect AUROC.
    positive = list(classes).index("promoter")
    v = np.zeros((2, len(filters)), dtype=np.float64)
    v[positive] = coefficients
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -2.6
    return {"filters": filters, "V": v, "b": b}
