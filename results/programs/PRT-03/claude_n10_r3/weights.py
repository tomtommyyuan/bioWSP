import numpy as np

# Hand-set model of HCD (NCE 28) fragment intensities of tryptic peptides.
# Every hidden unit is "gated" to one ion series (b / y) and one fragment charge:
#     relu(score(x) + M * (is_type + is_charge - 2))
# so it is exactly score(x) for its own ion series and 0 for the others.
# Within an ion series the score is an additive model of fragmentation chemistry
# (bond preferences, mobile-proton / basic-residue effects, position, m/z).

M = 50.0
Y1_BIAS = 0.36
B1_BIAS = 0.26
Y1_MZ = 0.0
BOND_SCALE = 1.5
SHORT_Y = 0.0
B_LEN = -0.02

# Additive effect of the residues around the cleaved bond (on the y1+ scale).
NSIDE = {  # residue N-terminal to the cleaved bond
    'D': 0.16, 'E': 0.05, 'H': 0.08, 'P': -0.28, 'G': -0.08,
    'I': 0.04, 'L': 0.03, 'V': 0.04, 'M': 0.02, 'F': 0.0, 'Y': 0.0,
    'S': -0.02, 'T': 0.0, 'N': 0.0, 'Q': 0.0, 'K': -0.03, 'R': -0.03,
    'A': 0.0, 'C': 0.0, 'W': 0.0,
}
CSIDE = {  # residue C-terminal to the cleaved bond
    'P': 0.40, 'G': -0.06, 'S': 0.0, 'D': -0.02, 'E': -0.02,
    'H': 0.0, 'K': -0.02, 'R': -0.02,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nF = len(features)
    units = []  # (gate, coef dict, bias, out weight)

    def bond(scale):
        scale = scale * BOND_SCALE
        d = {}
        for a, v in NSIDE.items():
            d['nside_' + a] = v * scale
        for a, v in CSIDE.items():
            d['cside_' + a] = v * scale
        return d

    def add(gate, coefs, bias, w):
        units.append((gate, coefs, bias, w))

    # ---------------- y ions, charge 1 ----------------
    g = ('ion_is_y', 'frag_charge_is_1')
    c = bond(1.0)
    c.update({'rest_n_R': -0.15, 'rest_n_H': -0.08, 'rest_n_K': -0.05,
              'frag_n_H': 0.03, 'frag_mz': Y1_MZ})
    add(g, c, Y1_BIAS, 1.0)
    add(g, {'frag_length': -1.0}, 3.0, SHORT_Y)        # y1, y2 weaker
    add(g, {'frag_length': -1.0, 'cterm_is_R': 1.0}, 1.0, 0.10)  # y1 of R
    add(g, {'peptide_length': -1.0, 'frag_length': 1.0}, 2.0, -0.15)  # y(n-1)
    add(g, {'frag_mz': 0.0012, 'precursor_charge': 0.8}, -3.52, -0.25)  # high-m/z 1+ at high z

    # ---------------- b ions, charge 1 ----------------
    g = ('ion_is_b', 'frag_charge_is_1')
    c = bond(0.6)
    c.update({'frag_length': B_LEN, 'frag_n_R': 0.15, 'frag_n_H': 0.08,
              'frag_n_K': 0.05, 'frag_mz': -0.0001})
    add(g, c, B1_BIAS, 1.0)
    add(g, {'frag_length': -1.0}, 2.0, -1.0)            # b1 not seen
    add(g, {'frag_length': -1.0}, 3.0, 0.05)            # b2 bump

    # ---------------- y ions, charge 2 ----------------
    g = ('ion_is_y', 'frag_charge_is_2')
    c = bond(0.6)
    c.update({'precursor_charge': 0.25, 'frag_rel_length': 0.4, 'frag_n_H': 0.1,
              'frag_n_R': 0.08, 'frag_n_K': 0.08, 'cterm_is_K': -0.08, 'cterm_is_R': -0.08})
    add(g, c, -0.75, 1.0)
    add(g, {'frag_length': -1.0}, 4.0, -0.08)           # short 2+ at low m/z
    add(g, {'peptide_length': -1.0, 'frag_length': 1.0}, 2.0, -0.15)  # y(n-1)

    # ---------------- b ions, charge 2 ----------------
    g = ('ion_is_b', 'frag_charge_is_2')
    c = bond(0.3)
    c.update({'precursor_charge': 0.15, 'frag_rel_length': 0.15, 'frag_n_R': 0.15,
              'frag_n_H': 0.1, 'frag_n_K': 0.05})
    add(g, c, -0.55, 1.0)
    add(g, {'peptide_length': -1.0, 'frag_length': 1.0}, 3.0, -0.08)  # b(n-1), b(n-2)

    # ---------------- charge 3 ----------------
    g = ('ion_is_y', 'frag_charge_is_3')
    c = bond(0.3)
    c.update({'precursor_charge': 0.15, 'frag_rel_length': 0.4, 'frag_n_H': 0.08,
              'frag_n_R': 0.05, 'frag_n_K': 0.05, 'cterm_is_K': -0.05, 'cterm_is_R': -0.05})
    add(g, c, -0.95, 1.0)
    add(g, {'peptide_length': -1.0, 'frag_length': 1.0}, 2.0, -0.1)  # y(n-1)
    g = ('ion_is_b', 'frag_charge_is_3')
    c = bond(0.15)
    c.update({'precursor_charge': 0.12, 'frag_rel_length': 0.15, 'frag_n_R': 0.1,
              'frag_n_H': 0.08})
    add(g, c, -1.0, 1.0)

    H = len(units)
    W1 = np.zeros((H, nF))
    b1 = np.zeros(H)
    W2 = np.zeros((1, H))
    for h, (gate, coefs, bias, w) in enumerate(units):
        for f in gate:
            W1[h, idx[f]] += M
        b1[h] = bias - M * len(gate)
        for f, v in coefs.items():
            W1[h, idx[f]] += v
        W2[0, h] = w
    return {
        'W0': np.zeros((1, nF)),
        'b': np.zeros(1),
        'W1': W1,
        'b1': b1,
        'W2': W2,
    }
