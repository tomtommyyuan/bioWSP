"""Hand-specified sequence propensities; no training or external inputs."""

import numpy as np


AA = 'ACDEFGHIKLMNPQRSTVWY'

# A coarse physical scale: core-forming side chains are unfavorable
# for disorder; solvated charges, proline, and polar side chains favor it.
PHYSICAL_IDP = np.array([
    0.00, -0.50, 0.30, 0.60, -0.80,
    0.20, 0.00, -0.60, 0.50, -0.50,
    -0.50, 0.20, 0.80, 0.40, 0.35,
    0.35, 0.10, -0.40, -1.00, -0.70,
], dtype=float)


def build(features, classes):
    filters = []
    coefficients = []

    def add_average(values, width, window, coefficient, bias=1.0):
        filters.append({
            'weight': np.tile(np.asarray(values, dtype=float) / width,
                              (width, 1)),
            'bias': float(bias),
            'pool': 'mean' if window > 1 else 'none',
            'window': window,
        })
        coefficients.append(coefficient)

    # Long disorder: broad context distinguishes a polar loop from a full IDR.
    add_average(PHYSICAL_IDP, 31, 65, 1.0)

    def indicator(letters):
        return np.array([float(aa in letters) for aa in AA])

    # A net charge of more than about one residue in ten discourages collapse.
    charge = indicator('KR') - indicator('DE')
    add_average(charge, 31, 65, 0.35, bias=-0.10)
    add_average(-charge, 31, 65, 0.35, bias=-0.10)

    # Repeats of polar/small residues have too little chemical diversity to
    # form a conventional globular core. Hydrophobic repeats are excluded.
    for aa in 'AGNPQSTDEKRH':
        add_average(indicator(aa), 31, 65, 0.40, bias=-0.20)

    # Cysteine-rich stretches often form disulfide or metal-stabilized domains.
    add_average(indicator('C'), 31, 65, -1.0, bias=-0.06)

    # Persistent short patches of bulky hydrophobics support a packed core.
    core = indicator('CFILMVWY') + 0.5 * indicator('A')
    add_average(core, 9, 65, -0.60, bias=-0.45)

    # Core depletion over a longer stretch is independent evidence of disorder.
    add_average(-core, 31, 65, 0.60, bias=0.25)

    # Charged coiled-coils can still fold through a hydrophobic heptad seam.
    seam = indicator('ILMVF') + 0.5 * indicator('A')
    seam += 0.6 * indicator('WY')
    heptad = np.zeros((28, 20), dtype=float)
    for position in (1, 4, 8, 11, 15, 18, 22, 25):
        heptad[position] += seam / 8.0
    heptad[:, AA.index('P')] -= 0.10
    heptad[:, AA.index('G')] -= 0.03
    filters.append({'weight': heptad, 'bias': -0.625,
                    'pool': 'max', 'window': 7})
    coefficients.append(-0.90)

    # Collagen is the important exception to proline/glycine-rich disorder:
    # a repeated G-X-Y phase, with proline in X/Y, supports a triple helix.
    collagen = np.zeros((30, 20), dtype=float)
    for position in range(30):
        if position % 3 == 0:
            collagen[position, AA.index('G')] = 1.0 / 10.0
        else:
            collagen[position, AA.index('G')] = -1.0 / 20.0
            collagen[position, AA.index('P')] = 0.5 / 20.0
    filters.append({'weight': collagen, 'bias': -0.85,
                    'pool': 'max', 'window': 31})
    coefficients.append(-1.60)

    # Remove the +1 offset of the linear physical-propensity filter. The
    # remaining 0.10 threshold and factor five set logits, not their ranking.
    v = np.zeros((2, len(filters)), dtype=float)
    v[1] = 5.0 * np.asarray(coefficients)
    return {'filters': filters, 'V': v,
            'b': np.array([0.0, -5.0 * (1.0 + 0.10)])}
