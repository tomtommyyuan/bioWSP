import numpy as np


def build(features, classes):
    """Hand-specified TATA motif, with the positional prior on both strands."""
    if list(classes) != ['no_promoter', 'promoter']:
        raise ValueError('Unexpected classes')

    filters = []
    coefficients = []

    def add(weight, bias, start, end, coefficient, pool='max'):
        filters.append(dict(weight=np.asarray(weight, dtype=float),
                            bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        coefficients.append(float(coefficient))

    def both_strands(weight, bias, start, end, coefficient):
        width = len(weight)
        add(weight, bias, start, end, coefficient)
        # The annotated promoter occupies bases 0..59. Reversing this
        # segment places either strand's TSS at transcriptional position 49.
        reverse = weight[::-1, ::-1]
        add(reverse, bias, 61 - end - width, 61 - start - width,
            coefficient)

    # A permissive TATAWAWR consensus. These are hand-written motif
    # probabilities, not a matrix estimated from benchmark sequences.
    tata = np.array([
        [.06, .04, .02, .88],
        [.90, .02, .03, .05],
        [.04, .02, .02, .92],
        [.92, .02, .02, .04],
        [.55, .015, .015, .42],
        [.87, .02, .025, .085],
        [.50, .02, .10, .38],
        [.45, .08, .40, .07],
    ])
    background = np.array([.30, .20, .20, .30])
    motif = np.log(tata / background)
    both_strands(motif, 0.0, 11, 30, .25)
    both_strands(motif, 0.0, 16, 25, .15)
    both_strands(motif, 0.0, 18, 23, .10)
    # TBP sites often have GC-rich flanks. Retain the core-only channel
    # as well, since this flanking preference is not obligatory.
    extended_probabilities = np.vstack([
        [[.10, .40, .40, .10]], tata,
        [[.15, .35, .35, .15]] * 3,
    ])
    extended = np.log(extended_probabilities / background)
    both_strands(extended, -.5, 10, 29, .25)
    both_strands(extended, -.5, 15, 24, .15)
    both_strands(extended, -.5, 17, 22, .10)

    # The initiator straddles the TSS (A at consensus position 2).
    # Permit one base of uncertainty in transcript initiation.
    initiator = np.array([
        [.10, .45, .10, .35],
        [.05, .55, .05, .35],
        [.70, .05, .20, .05],
        [.25, .25, .25, .25],
        [.45, .05, .05, .45],
        [.10, .40, .10, .40],
        [.10, .40, .10, .40],
    ])
    both_strands(np.log(initiator / background), -1.0, 46, 49, .15)
    both_strands(np.log(initiator / background), -1.0, 47, 48, .20)

    # Promoter chromatin is associated with GC-rich sequence and, for a
    # subset of TATA promoters, unmethylated CpG islands. Sequence alone
    # provides only indirect evidence for these chromatin properties.
    add([[0., 1., 1., 0.]], 0., 0, 300, 8.0, pool='mean')
    add([[0., 1., 0., 0.], [0., 0., 1., 0.]], -1.,
        0, 299, 20.0, pool='mean')
    # Local promoter composition: the two ends of the annotated region
    # flank the possible TATA positions and include either strand's TSS.
    add([[0., 1., 1., 0.]], 0., 0, 12, 1.5, pool='mean')
    add([[0., 1., 1., 0.]], 0., 48, 60, 1.5, pool='mean')
    add([[0., 1., 0., 0.], [0., 0., 1., 0.]], -1.,
        0, 59, 6.0, pool='mean')

    v = np.zeros((2, len(filters)), dtype=float)
    v[1] = coefficients
    # Center GC at 42% and CpG at 1%; require modest motif evidence.
    intercept = -3.0 - 11.0 * .42 - 26.0 * .01
    return {'filters': filters, 'V': v, 'b': np.array([0., intercept])}
