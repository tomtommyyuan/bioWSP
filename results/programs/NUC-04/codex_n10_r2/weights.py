import numpy as np


def build(features, classes):
    """Return eight fixed filters; no training, file access, or randomness."""
    # A, C, G, T probabilities for a TATAWAWR-like TBP recognition site.
    # These are biological priors, not estimates from benchmark sequences.
    tata = np.array([
        [0.04, 0.12, 0.05, 0.79],
        [0.90, 0.02, 0.03, 0.05],
        [0.01, 0.03, 0.01, 0.95],
        [0.90, 0.02, 0.03, 0.05],
        [0.65, 0.02, 0.02, 0.31],
        [0.90, 0.01, 0.03, 0.06],
        [0.57, 0.02, 0.10, 0.31],
        [0.40, 0.10, 0.40, 0.10],
    ], dtype=float)
    # TBP sites often sit between GC-rich flanks. Their preferences are much
    # weaker than the core motif and must not act as hard requirements.
    # Four left-flank bases + eight core bases + nine right-flank bases = 21.
    flank_left = np.array([[0.20, 0.30, 0.30, 0.20],
                           [0.20, 0.30, 0.30, 0.20],
                           [0.20, 0.30, 0.30, 0.20],
                           [0.15, 0.35, 0.35, 0.15]])
    flank_right = np.array([[0.20, 0.25, 0.35, 0.20],
                            [0.20, 0.30, 0.30, 0.20],
                            [0.20, 0.30, 0.35, 0.15],
                            [0.20, 0.30, 0.35, 0.15],
                            [0.20, 0.30, 0.35, 0.15],
                            [0.20, 0.30, 0.35, 0.15],
                            [0.20, 0.30, 0.30, 0.20],
                            [0.20, 0.30, 0.30, 0.20],
                            [0.20, 0.30, 0.30, 0.20]])
    motif = np.log(np.vstack((flank_left, tata, flank_right)) / 0.25)
    filters, coefficients = [], []

    def add(weight, bias, start, end, coefficient, pool='max'):
        filters.append(dict(weight=np.asarray(weight, dtype=float),
                            bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        coefficients.append(float(coefficient))

    # TATA starts most often about 30 bases upstream of initiation.
    # The wider pool admits the biological variation in TATA/TSS spacing.
    for weight, tss, reverse in ((motif, 49, False),
                                 (motif[::-1, ::-1], 10, True)):
        for lo, hi, coefficient in ((-32, -24, 0.75), (-35, -20, 0.25)):
            if reverse:
                tail = len(tata) + len(flank_right) - 1
                start, end = tss - hi - tail, tss - lo - tail + 1
            else:
                start = tss + lo - len(flank_left)
                end = tss + hi - len(flank_left) + 1
            add(weight, -2.0, start, end, coefficient)

    # Human promoter regions often have elevated GC and CpG content.
    # Keep composition weaker than a well-positioned, high-quality TATA box.
    # A two-position match with bias -1 is exactly the CpG indicator.
    add([[0.0, 1.0, 1.0, 0.0]], 0.0, 0, 300, 4.0, 'mean')
    add([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        -1.0, 0, 299, 12.0, 'mean')

    # A weak initiator signal close to the annotated TSS: YYANWYY.
    # Initiators are optional, so their contribution is small and positive.
    initiator = np.log(np.array([
        [0.05, 0.45, 0.05, 0.45],
        [0.05, 0.45, 0.05, 0.45],
        [0.80, 0.05, 0.10, 0.05],
        [0.25, 0.25, 0.25, 0.25],
        [0.45, 0.05, 0.05, 0.45],
        [0.05, 0.45, 0.05, 0.45],
        [0.05, 0.45, 0.05, 0.45],
    ]) / 0.25)
    add(initiator, -1.0, 46, 49, 0.25)
    add(initiator[::-1, ::-1], -1.0, 5, 8, 0.25)

    v = np.zeros((len(classes), len(filters)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    v[classes.index('promoter')] = coefficients
    # Approximate search correction: two strands times sixteen broad-pool
    # starts. The +2 compensates for the TATA filters' activation threshold.
    # Center composition on rough human-background GC and CpG frequencies.
    # This is a heuristic decision offset, not a probability calibration.
    b[classes.index('promoter')] = (
        2.0 - np.log(32.0) - 4.0 * 0.42 - 12.0 * 0.012
    )
    return dict(filters=filters, V=v, b=b)
