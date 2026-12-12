"""Hand-specified filters for cleaved mammalian secretory signal peptides."""

import numpy as np


def build(features, classes):
    aa = "ACDEFGHIKLMNPQRSTVWY"
    filters = []
    coefficients = []

    def vector(values, default=0.0):
        return np.array([values.get(a, default) for a in aa], dtype=float)

    # A qualitative membrane-insertion scale. Alanine and cysteine are
    # particularly welcome in the relatively short signal-peptide h-region.
    hydro = vector(dict(A=.55, C=1.0, D=-1.8, E=-1.8, F=1.0,
                        G=-.10, H=-.9, I=.95, K=-1.8, L=1.4,
                        M=1.0, N=-.9, P=-1.1, Q=-.8, R=-1.8,
                        S=-.25, T=-.10, V=.90, W=.90, Y=.35))

    def add(weight, bias, start, end, coefficient, pool="max"):
        filters.append(dict(weight=np.asarray(weight, dtype=float),
                            bias=float(bias), start=start, end=end,
                            pool=pool))
        coefficients.append(coefficient)

    # Several lengths make the h-region detector tolerant of a short core,
    # an occasional polar residue, and variable signal-peptide lengths.
    for width, threshold, coefficient in [(8, .35, 1.1),
                                           (11, .30, 1.8),
                                           (14, .25, 1.3),
                                           (17, .20, .7)]:
        for start, end, location_weight in [(1, 17, 1.0),
                                             (1, 9, .5),
                                             (17, 25, .25)]:
            add(np.tile(hydro / width, (width, 1)), -threshold,
                start, end, coefficient * location_weight)

    # A short hydrophobic helix followed by a less hydrophobic c-region,
    # with small uncharged residues at positions -3 and -1 of cleavage.
    small3 = vector(dict(A=1.0, C=.7, G=.8, S=.8, T=.6, V=.4,
                         I=.1, L=-.25), -1.4)
    small1 = vector(dict(A=1.1, C=.8, G=1.0, S=1.0, T=.5), -2.0)
    c_region = vector(dict(A=.2, C=.1, G=.4, S=.4, T=.3, N=.2,
                           Q=.2, D=.1, E=.1, P=.1, K=-.4, R=-.4,
                           L=-.8, I=-.8, V=-.6, F=-.8,
                           M=-.7, W=-.7, Y=-.3, H=0))
    for core in (8, 11, 14):
        for gap in (3, 5, 7):
            width = core + gap + 1
            weight = np.zeros((width, 20))
            weight[:core] = hydro / core
            weight[core:core+gap] += .40 * c_region / gap
            weight[-4] += .17 * small3
            weight[-2] += .23 * small1
            weight[-1, aa.index("P")] -= .50
            for start, end, location_weight in [(1, 23, .75),
                                                 (1, 12, .35)]:
                add(weight, -.65, start, end, 1.0 * location_weight)
            if core == 14 and gap == 7:
                # A small allowance for cleavage as late as residue 46.
                add(weight, -.65, 23, 26, .20)

    # Charge in the first few residues helps establish the topology, while
    # many acidic residues suggest a cytosolic or mitochondrial sequence.
    charge = vector(dict(K=1, R=1, D=-1, E=-1))
    add(np.tile(charge / 7, (7, 1)), 0, 1, 2, .25)
    acid = vector(dict(D=1, E=1))
    add(np.tile(acid / 15, (15, 1)), 0, 1, 2, -1.4)
    add(np.tile(acid / 8, (8, 1)), 0, 1, 2, -3.0)

    # Weak, diffuse h-region evidence still helps rank borderline sequences
    # when none of the more selective core/cleavage gates activates.
    add(np.tile(hydro / 12, (12, 1)), .25, 1, 18, .8)

    # Unusually long unbroken helices, especially later in the N terminus,
    # are more characteristic of uncleaved membrane anchors.
    add(np.tile(hydro / 23, (23, 1)), -.62, 5, 25, -3.0)
    add(np.tile(hydro / 19, (19, 1)), -.55, 25, 48, -.6)

    # Positive charge on the cytosolic side of an N-terminal membrane helix
    # is evidence for an uncleaved signal anchor (the positive-inside rule).
    basic = vector(dict(K=1, R=1))
    for core in (14, 18):
        weight = np.zeros((core + 6, 20))
        weight[:core] = hydro / core
        weight[core:] = .9 * basic / 6
        add(weight, -.95, 1, 24, -1.5)

    v = np.zeros((2, len(filters)))
    v[1] = coefficients
    return dict(filters=filters, V=v, b=np.array([0.0, -3.1]))
