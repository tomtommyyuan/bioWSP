import numpy as np


def build(features, classes):
    """Hand-written TATAWAAR evidence at the two possible promoter locations."""
    # These are qualitative consensus probabilities, not an estimated PWM.
    # Rows are T, A, T, A, W, A, A, R; columns are A, C, G, T.
    tata_prob = np.array([
        [0.03, 0.02, 0.05, 0.90],
        [0.90, 0.03, 0.02, 0.05],
        [0.05, 0.02, 0.08, 0.85],
        [0.90, 0.02, 0.03, 0.05],
        [0.50, 0.02, 0.03, 0.45],
        [0.85, 0.03, 0.07, 0.05],
        [0.65, 0.05, 0.20, 0.10],
        [0.45, 0.05, 0.40, 0.10],
    ])
    background = np.array([0.30, 0.20, 0.20, 0.30])
    tata = np.log(tata_prob / background)
    filters = []
    coefficients = []

    def add(weight, bias, start, end, coefficient, pool='max'):
        filters.append(dict(weight=np.array(weight, dtype=float),
                            bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        coefficients.append(float(coefficient))

    def strand_pair(weight, bias, start, end, coefficient):
        add(weight, bias, start, end, coefficient)
        # The plus TSS is 49, minus TSS 10: their coordinate sum is 59.
        # Reflect a width-w match starting at t to 60-w-t.
        width = len(weight)
        add(weight[::-1, ::-1], bias,
            61 - width - end, 61 - width - start, coefficient)

    # Main range: motif starts 33 to 23 bases upstream of the TSS.
    strand_pair(tata, -2.0, 16, 27, 0.25)
    # Give less weight to unusually spaced TATA boxes (-40 to -16).
    strand_pair(tata, -2.0, 9, 34, 0.125)
    strand_pair(tata, -2.0, 18, 24, 0.125)
    # TBP recognizes the TATAWA core; the last two bases are more variable.
    strand_pair(tata[:6], -1.0, 16, 27, 0.125)
    strand_pair(tata[:6], -1.0, 9, 34, 0.0625)
    strand_pair(tata[:6], -1.0, 18, 24, 0.0625)
    # An AT-rich binding site with GC-enriched flanks is more promoter-like
    # than the same site inside a uniformly AT-rich stretch. Average this
    # context-sensitive core with the ordinary core, retaining its total weight.
    contextual_core = np.tile(np.array([-0.05, 0.075, 0.075, -0.05]), (22, 1))
    contextual_core[8:14] = tata[:6]
    strand_pair(contextual_core, -1.0, 8, 19, 0.125)
    strand_pair(contextual_core, -1.0, 1, 26, 0.0625)
    strand_pair(contextual_core, -1.0, 10, 16, 0.0625)
    # A long microsatellite can match TATA repeatedly in both orientations.
    for word in ('ATATATATATAT', 'TATATATATATA'):
        repeat_weight = np.array([[float(base == c) for c in 'ACGT']
                                  for base in word])
        add(repeat_weight, -10.0, 4, 45, -1.0)

    # Weak initiator evidence: a pyrimidine precedes a purine TSS, usually A.
    # The older YYANWYY consensus is deliberately soft outside those two bases.
    initiator_prob = np.array([
        [0.10, 0.45, 0.05, 0.40],
        [0.05, 0.65, 0.05, 0.25],
        [0.60, 0.025, 0.35, 0.025],
        [0.25, 0.25, 0.25, 0.25],
        [0.35, 0.20, 0.10, 0.35],
        [0.15, 0.45, 0.10, 0.30],
        [0.15, 0.40, 0.10, 0.35],
    ])
    initiator = np.log(initiator_prob / 0.25)
    strand_pair(initiator, -0.5, 47, 48, 0.20)
    strand_pair(initiator, -0.5, 46, 49, 0.10)
    # A YR start site is common even when the longer initiator is noncanonical.
    strand_pair(np.array([[0.0, 1.0, 0.0, 1.0],
                          [1.0, 0.0, 1.0, 0.0]]),
                -1.0, 48, 49, 0.5)

    # A width <=32 filter can link a TATA core and the exact YR start site.
    # Six is greater than the largest possible core response, so either
    # incorrect start-site base switches this additional evidence off.
    for distance in range(25, 32):
        joint = np.zeros((distance + 1, 4))
        joint[:6] = tata[:6]
        joint[-2] = [0.0, 6.0, 0.0, 6.0]
        joint[-1] = [6.0, 0.0, 6.0, 0.0]
        strand_pair(joint, -13.0, 49 - distance, 50 - distance, 0.125)

    # Promoter surroundings tend to be GC enriched compared with the roughly
    # 40% GC human-genome background. Keep this weaker than a strong TATA hit.
    add([[0.0, 1.0, 1.0, 0.0]], 0.0, 0, 300, 4.0, pool='mean')
    # The first 60 bases contain the core promoter on either strand.
    add([[0.0, 1.0, 1.0, 0.0]], 0.0, 0, 60, 2.0, pool='mean')
    # Unmethylated promoter regions are less depleted of CpG dinucleotides.
    add([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        -1.0, 0, 299, 12.0, pool='mean')

    V = np.zeros((len(classes), len(filters)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    positive = classes.index('promoter')
    V[positive] = coefficients
    # Two YR tests each have probability 1/4 under a strand-balanced null.
    b[positive] = -1.8 - 6.0 * 0.40 - 12.0 * 0.01 - 2.0 * 0.25 * 0.5
    return {'filters': filters, 'V': V, 'b': b}
