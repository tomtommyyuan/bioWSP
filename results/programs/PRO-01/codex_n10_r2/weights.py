"""A hand-written detector of cleavable mammalian secretory signals.

All scales and coefficients below are fixed biochemical judgements.  There is
no training, data access, randomness, or parameter estimation in this module.
"""

import numpy as np


AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'


def build(features, classes):
    # A signal-core scale: leucine-rich helices are favoured, whereas charges,
    # proline, and strongly polar side chains interrupt the hydrophobic core.
    core = np.array([
        .65, 1.00, -1.80, -1.80, 1.00, -.10, -.70, .65, -1.80, 1.35,
        .75, -1.00, -1.00, -.90, -1.80, -.15, .00, .75, 1.00, .15,
    ])
    # Signal peptidase I favours small neutral residues at -3 and -1.
    minus3 = np.array([
        1.0, .6, -.7, -.7, -.9, .8, -.5, -.3, -1.0, -.6,
        -.5, -.2, -1.2, -.3, -1.0, .8, .6, .3, -1.0, -.9,
    ])
    minus1 = np.array([
        1.0, .7, -1.0, -1.0, -1.2, .9, -.9, -.9, -1.2, -1.0,
        -1.0, -.5, -1.5, -.7, -1.2, .9, .5, -.4, -1.3, -1.2,
    ])
    polar = np.array([
        .0, -.2, .8, .8, -.6, .5, .3, -.6, .2, -.7,
        -.5, .6, .4, .5, .2, .6, .4, -.5, -.6, -.5,
    ])
    basic = np.array([float(aa in 'KR') for aa in AMINO_ACIDS])
    acidic = np.array([float(aa in 'DE') for aa in AMINO_ACIDS])
    proline = np.array([float(aa == 'P') for aa in AMINO_ACIDS])
    filters, output = [], []

    def add(weight, bias, start, end, coefficient, pool='max'):
        filters.append(dict(weight=np.asarray(weight, dtype=float),
                            bias=float(bias), start=start, end=end, pool=pool))
        output.append(float(coefficient))

    # Several core lengths cover the short h-regions of cleaved signals.
    for length, coefficient in ((8, 2.0), (12, 3.0), (16, 1.5)):
        add(np.tile(core / length, (length, 1)), -.25,
            1, 19, coefficient)

    # Joint evidence for an h-region, a short polar c-region, and cleavage.
    # Each filter keeps these features in their correct relative positions.
    for h_length in (9, 12, 15):
        for c_length in (3, 5, 7):
            cut = h_length + c_length
            weight = np.zeros((cut + 2, 20))
            weight[:h_length] += core / h_length
            weight[h_length:cut] += .18 * polar / c_length
            weight[cut - 3] += .12 * minus3
            weight[cut - 1] += .20 * minus1
            weight[cut - 2] -= .10 * proline
            weight[cut] -= .16 * proline
            weight[cut:cut + 2] += .06 * polar
            add(weight, -.35, 1, 20, .65)

    # A positively charged n-region followed by a hydrophobic h-region is
    # a second, independent indication of a classical secretory signal.
    for h_length in (10, 14):
        weight = np.zeros((h_length + 3, 20))
        weight[0] = .35 * basic
        weight[:3] -= .15 * acidic
        weight[3:] = .75 * core / h_length
        add(weight, -.40, 1, 9, .60)

    # Full n/h/c arrangements couple the charge, core, and cleavage evidence
    # in one alignment. Their small output weights supplement the more
    # permissive pairwise filters for variable natural signal sequences.
    for n_length in (3, 5):
        for h_length in (10, 13):
            h_end = n_length + h_length
            cut = h_end + 5
            weight = np.zeros((cut + 2, 20))
            weight[:n_length] = .10 * basic - .15 * acidic
            weight[n_length:h_end] = core / h_length
            weight[h_end:cut] = .18 * polar / 5
            weight[cut - 3] += .12 * minus3
            weight[cut - 1] += .20 * minus1
            weight[cut - 2] -= .10 * proline
            weight[cut] -= .16 * proline
            weight[cut:cut + 2] += .06 * polar
            add(weight, -.50, 0, 7, .30)

    # Very long uninterrupted hydrophobic segments favour a membrane anchor.
    for length in (20, 24):
        add(np.tile(core / length, (length, 1)), -.60,
            1, 23, -3.0)

    # A basic cluster immediately after the helix supports positive-inside
    # topology of an uncleaved signal anchor rather than a cleavage region.
    # Neither charges alone nor hydrophobicity alone can cross this threshold.
    # Emphasize the last four helix residues so that a polar cleavage region
    # separates a valid signal from any basic residues in the mature protein.
    for h_length in (10, 14):
        weight = np.zeros((h_length + 4, 20))
        weight[:h_length] = .30 * core / h_length
        weight[h_length - 4:h_length] += .50 * core / 4
        weight[h_length:h_length + 4] = .15 * basic
        add(weight, -1.10, 1, 20, -3.0)

    # Weak n-region evidence.  Charges are most informative in the core;
    # occasional acidic residues at the very beginning are only a mild cost.
    add(acidic[None, :], 0., 1, 11, -1.0, 'mean')
    add(basic[None, :], 0., 1, 7, .25, 'mean')

    coefficients = np.array(output, dtype=float)
    return dict(filters=filters,
                V=np.stack((np.zeros_like(coefficients), coefficients)),
                b=np.array([0., -5.0]))
