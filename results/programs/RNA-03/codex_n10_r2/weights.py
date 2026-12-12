import numpy as np


def build(features, classes):
    """Hand-specified RBFOX2 sequence recognition; no learned parameters."""
    filters = []
    coefficients = []

    def exact(motif, coefficient, start=0, end=None, pool='max'):
        width = len(motif)
        if end is None:
            end = 102 - width
        weight = np.zeros((width, 4), dtype=float)
        for j, base in enumerate(motif):
            weight[j, 'ACGU'.index(base)] = 1.0
        filters.append(dict(weight=weight, bias=1.0-width,
                            pool=pool, start=start, end=end))
        coefficients.append(coefficient * (end-start if pool == 'mean' else 1.0))

    # The five-base core and its high-affinity upstream U.
    exact('GCAUG', 3.0)
    exact('UGCAUG', 1.2)
    # Multiple sites provide independent opportunities for binding.
    exact('GCAUG', 0.50, pool='mean')
    exact('UGCAUG', 0.15, pool='mean')
    # Peak centres are imprecise: use a broad, gently weighted central zone.
    exact('GCAUG', 0.80, start=18, end=79)
    exact('UGCAUG', 0.30, start=18, end=78)

    # Graded recognition: terminal G and the GC core are most constrained.
    # Penalties express relative recognition costs, not fitted frequencies.
    costs = np.array([
        [0.6, 0.6, 0.6, 0.0],  # upstream U improves affinity
        [1.8, 2.4, 0.0, 2.4],  # G
        [1.8, 0.0, 2.4, 1.4],  # C
        [0.0, 1.6, 1.6, 1.0],  # A; U occurs in secondary sites
        [1.8, 1.4, 1.8, 0.0],  # U
        [2.4, 2.4, 0.0, 2.4],  # terminal G
    ])
    for start, end, coefficient in ((0, 96, 0.65), (18, 78, 0.25)):
        filters.append(dict(weight=-costs, bias=2.5, pool='max',
                            start=start, end=end))
        coefficients.append(coefficient)

    # Lower-affinity Rbfox secondary recognition sequences.
    exact('GCUUG', 0.45)
    exact('GAAUG', 0.35)
    exact('GCUUG', 0.10, pool='mean')
    exact('GAAUG', 0.08, pool='mean')

    # Broad GU content is weak evidence for the same cofactor-compatible
    # sequence environment as the short tracts below.
    for start, end, coefficient in ((0, 101, 1.5), (20, 81, 0.5)):
        filters.append(dict(weight=np.array([[0.0, 0.0, 1.0, 1.0]]),
                            bias=0.0, pool='mean', start=start, end=end))
        coefficients.append(coefficient)

    # Weak contextual evidence for RBFOX-associated hnRNP recognition:
    # G tracts (hnRNP H), GU repeats (hnRNP M), and U tracts (hnRNP C).
    for motif, presence, count in (('GGG', 0.20, 0.08),
                                   ('GUGUG', 0.35, 0.10),
                                   ('UUUU', 0.15, 0.04)):
        exact(motif, presence)
        exact(motif, count, pool='mean')

    # hnRNP M recognition tolerates irregular GU-rich sequence as well as
    # perfect alternation. Score the density of short GU-rich segments.
    for start, end, coefficient in ((0, 94, 1.5), (20, 74, 0.5)):
        filters.append(dict(weight=np.tile([0.0, 0.0, 1.0, 1.0], (8, 1)),
                            bias=-6.0, pool='mean', start=start, end=end))
        coefficients.append(coefficient)

    # A 3' U extends the preferred recognition sequence. Nearby GU-rich
    # flanks give a small bonus only when the five-base core is intact.
    exact('GCAUGU', 0.25)
    exact('UGCAUGU', 0.50)
    flank_weight = np.tile([0.0, 0.0, 0.05, 0.05], (25, 1))
    for j, base in enumerate('GCAUG', start=10):
        flank_weight[j, :] = -4.0
        flank_weight[j, 'ACGU'.index(base)] = 0.0
    filters.append(dict(weight=flank_weight, bias=0.0, pool='max',
                        start=0, end=77))
    coefficients.append(1.0)

    return dict(filters=filters,
                V=np.array([np.zeros(len(filters)), coefficients], dtype=float),
                b=np.array([0.0, -2.0], dtype=float))
