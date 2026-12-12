"""A sequence-only, hand-written secondary-structure model.

All parameters are fixed biochemical rules; there is no fitting or data access.
"""
import numpy as np


AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'

# Chou--Fasman alpha-helix and beta-sheet relative propensities.
HELIX = np.array([1.42, .70, 1.01, 1.51, 1.13, .57, 1.00, 1.08,
                  1.16, 1.21, 1.45, .67, .57, 1.11, .98, .77,
                  .83, 1.06, 1.08, .69])
STRAND = np.array([.83, 1.19, .54, .37, 1.38, .75, .87, 1.60,
                   .74, 1.30, 1.05, .89, .55, 1.10, .93, .75,
                   1.19, 1.70, 1.37, 1.47])
# Average two classical propensity scales to temper source-specific effects.
LEVITT_HELIX = np.array([1.29, 1.11, 1.04, 1.44, 1.07, .56, .97, .97,
                         1.23, 1.30, 1.47, .90, .52, 1.27, .96, .82,
                         .82, .91, .99, .72])
LEVITT_STRAND = np.array([.90, .74, .72, .75, 1.32, .92, 1.08, 1.45,
                          .77, 1.02, .97, .76, .64, .80, .99, .95,
                          1.21, 1.49, 1.14, 1.25])
HELIX = (HELIX + LEVITT_HELIX) / 2.
STRAND = (STRAND + LEVITT_STRAND) / 2.
PRIOR = np.array([.318, .216, .466])


def build(features, classes):
    assert list(classes) == ['helix', 'strand', 'coil']
    filters, output = [], []
    intercept = np.log(PRIOR).copy()

    def linear(table, kernel, destination, scale):
        kernel = np.asarray(kernel, dtype=float)
        kernel /= kernel.sum()
        weight = kernel[:, None] * np.asarray(table)[None, :]
        # Keep this ReLU in its linear region, even with missing residues.
        offset = 1. + np.maximum(0., -weight.min(axis=1)).sum()
        filters.append(dict(weight=weight.tolist(), bias=float(offset),
                            pool='none', window=1))
        column = np.zeros(3)
        column[destination] = scale
        output.append(column)
        intercept[:] -= column * offset

    coil = (1. - PRIOR[0] * HELIX - PRIOR[1] * STRAND) / PRIOR[2]
    helix_odds = np.log(HELIX / coil)
    strand_odds = np.log(STRAND / coil)

    # Helices need a longer supporting stretch than individual beta strands.
    linear(helix_odds, [1, 2, 3, 4, 4, 4, 3, 2, 1], 0, 3.3)
    linear(strand_odds, [1, 2, 2, 2, 1], 1, 3.3)
    linear(helix_odds, [1], 0, .4)
    linear(strand_odds, [1], 1, .4)

    # Hydrophobic moments: a beta strand presents alternating side chains;
    # an alpha helix rotates approximately 100 degrees per residue.
    # Rounded, clipped consensus hydrophobicities avoid an outsize effect
    # from a single charged side chain.
    hydrophobicity = np.array([.6, .3, -.9, -.7, 1., .0, -.4, 1.,
                               -1., 1., .6, -.8, .0, -.8, -1., -.2,
                               -.1, 1., .8, .3])

    def motif(weight, bias, column, pool='none', window=1):
        filters.append(dict(weight=np.asarray(weight).tolist(), bias=float(bias),
                            pool=pool, window=window))
        output.append(np.asarray(column, dtype=float))

    for phase in [0., np.pi / 2., np.pi, 3. * np.pi / 2.]:
        wave = np.cos(np.arange(-5, 6) * np.deg2rad(100.) + phase) / 11.
        motif(wave[:, None] * hydrophobicity[None, :], -.15, [.8, 0., 0.])
    for phase in [1., -1.]:
        wave = phase * (-1.) ** np.arange(7) / 7.
        motif(wave[:, None] * hydrophobicity[None, :], -.2, [-.4, 1.5, 0.])

    # A proline cannot donate the backbone hydrogen bond. Its effect is
    # directional: it can initiate a helix but disrupts a preceding helix.
    proline = np.zeros((7, 20))
    proline[3:, AMINO_ACIDS.index('P')] = [.7, .4, .2, .1]
    motif(proline, 0., [-1., 0., 0.])
    proline_center = np.zeros((1, 20))
    proline_center[0, AMINO_ACIDS.index('P')] = 1.
    motif(proline_center, 0., [0., -.4, 0.])

    # Polar N-caps can satisfy otherwise unsatisfied helix backbone donors.
    # Glycine is common immediately after a helix rather than in its core.
    caps = np.zeros((5, 20))
    for aa in 'DNST':
        caps[1, AMINO_ACIDS.index(aa)] = .15
        caps[0, AMINO_ACIDS.index(aa)] = .05
    caps[1, AMINO_ACIDS.index('P')] = .1
    caps[3, AMINO_ACIDS.index('G')] = .1
    caps[4, AMINO_ACIDS.index('G')] = .05
    caps[2, AMINO_ACIDS.index('G')] = -.1
    caps[2, AMINO_ACIDS.index('D')] = -.15
    caps[2, AMINO_ACIDS.index('N')] = -.1
    caps[2, AMINO_ACIDS.index('S')] = -.05
    motif(caps, 1., [1., 0., 0.])
    intercept[0] -= 1.

    # A small boundary correction, since some inputs are excised domains.
    motif(-np.ones((7, 20)), 6., [-.25, -.1, 0.])

    # A strongly favorable short nucleus supports nearby weaker residues.
    # Max pooling is a bounded approximation to segment extension in the
    # classical propensity method; it cannot extend indefinitely.
    nucleus_h = np.log(HELIX).copy()
    nucleus_h[AMINO_ACIDS.index('P')] -= .4
    nucleus_h[AMINO_ACIDS.index('G')] -= .1
    nucleus_kernel = np.array([.5, 1., 1., 1., 1., 1., .5]) / 6.
    motif(nucleus_kernel[:, None] * nucleus_h[None, :], -.08,
          [2., 0., 0.], pool='max', window=5)
    motif(np.ones((5, 1)) * np.log(STRAND)[None, :] / 5., -.1,
          [0., 1.8, 0.], pool='max', window=3)

    return dict(filters=filters, V=np.asarray(output).T.tolist(),
                b=intercept.tolist())
