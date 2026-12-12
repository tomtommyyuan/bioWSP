import numpy as np


_IUPAC = {
    'A': 'A', 'C': 'C', 'G': 'G', 'T': 'T', 'R': 'AG', 'Y': 'CT',
    'W': 'AT', 'S': 'CG', 'M': 'AC', 'K': 'GT', 'B': 'CGT',
    'D': 'AGT', 'H': 'ACT', 'V': 'ACG', 'N': 'ACGT',
}


def build(features, classes):
    """Hand-written sequence priors for human promoters; no fitted parameters."""
    if list(classes) != ['no_promoter', 'promoter']:
        raise ValueError('Expected no_promoter, promoter class order')
    filters = []
    coefficients = []

    def add(weight, bias, pool, start, end, coefficient):
        filters.append({'weight': np.asarray(weight, dtype=float),
                        'bias': float(bias), 'pool': pool,
                        'start': int(start), 'end': int(end)})
        coefficients.append(float(coefficient))

    def motif(sequence, start, end, coefficient, allowance=1.):
        # Exact matches activate by one. With allowance=2, one mismatch
        # activates by one half. N contributes neither evidence nor penalty.
        weight = np.zeros((len(sequence), 4))
        informative = 0
        for j, symbol in enumerate(sequence):
            if symbol == 'N':
                continue
            informative += 1
            for base in _IUPAC[symbol]:
                weight[j, 'ACGT'.index(base)] = 1. / allowance
        add(weight, 1. - informative / allowance,
            'max', start, end, coefficient)

    # GC-rich sequence and CpG retention are the dominant sequence priors.
    # Equal contributions from the full window and its TSS-proximal half
    # emphasize the promoter over distal transcribed sequence.
    add([[0., 1., 1., 0.]], 0., 'mean', 0, 300, 2.)
    add([[0., 1., 1., 0.]], 0., 'mean', 0, 150, 2.)
    add([[0., 1., 0., 0.], [0., 0., 1., 0.]],
        -1., 'mean', 0, 299, 20.)
    add([[0., 1., 0., 0.], [0., 0., 1., 0.]],
        -1., 'mean', 0, 149, 20.)

    # Local GC enrichment above the conventional 50% island criterion.
    add(np.tile([0., 1., 1., 0.], (32, 1)) / 32.,
        -.5, 'mean', 0, 269, 2.)
    add(np.tile([0., 1., 1., 0.], (32, 1)) / 32.,
        -.5, 'mean', 0, 119, 2.)

    # TSS is near 50, placing the TATA box near 20. The longer
    # consensus receives additional support beyond the six-base core.
    motif('TATAWA', 14, 31, .85)
    motif('TATAWAAR', 14, 31, .85)
    motif('YYANWYY', 46, 51, .5)
    motif('YR', 49, 50, .15)

    # Proximal SP1, ETS, NRF1, E2F, CRE, and CCAAT-box consensus sites.
    motif('GGGCGG', 0, 141, .45)
    motif('CCGCCC', 0, 141, .45)
    motif('CCGGAAGT', 0, 121, .6, 2.)
    motif('ACTTCCGG', 0, 121, .6, 2.)
    motif('GCGCATGCGC', 0, 141, 1., 2.)
    motif('TTTSSCGC', 0, 111, .6)
    motif('GCGSSAAA', 0, 111, .6)
    motif('TGACGTCA', 0, 121, .6, 2.)
    motif('CCAAT', 0, 26, .25)
    motif('ATTGG', 0, 26, .25)

    # Promoter-associated strand skew: G-rich sense strand downstream,
    # with the weaker opposite asymmetry upstream of initiation.
    add([[0., 0., 1., 0.]], 0., 'mean', 60, 250, 1.5)
    add([[0., 1., 0., 0.]], 0., 'mean', 60, 250, -1.5)
    add([[0., 1., 0., 0.]], 0., 'mean', 0, 45, .75)
    add([[0., 0., 1., 0.]], 0., 'mean', 0, 45, -.75)

    # Methylated CpGs are lost over evolutionary time to TpG/CpA.
    # A weak contrast against these products complements CpG abundance.
    for pair in ('TG', 'CA'):
        weight = np.zeros((2, 4))
        for j, base in enumerate(pair):
            weight[j, 'ACGT'.index(base)] = 1.
        add(weight, -1., 'mean', 0, 299, -2.)
        add(weight, -1., 'mean', 0, 149, -2.)

    # Sparse width-31 filter for TATA/initiator spacing near the TSS.
    motif('TATAWA' + 'N' * 23 + 'YR', 18, 24, .6)
    # YY1, MAZ/GA-box (both strands), and the palindromic E-box.
    motif('CGCCATNTT', 35, 101, .6, 2.)
    motif('GGGAGGG', 0, 121, .35)
    motif('CCCTCCC', 0, 121, .35)
    motif('CACGTG', 0, 121, .4)

    v = np.zeros((2, len(filters)))
    v[1] = coefficients
    # Heuristic composition threshold -3.3, plus 0.5 to center the
    # depletion contrast at two dinucleotides of frequency 1/16 each.
    return {'filters': filters, 'V': v, 'b': np.array([0., -2.8])}
