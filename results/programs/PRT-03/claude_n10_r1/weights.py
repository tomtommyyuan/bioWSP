"""Hand-set model of HCD (NCE 28) fragment-ion intensities of tryptic peptides.

Structure: every hidden unit is "gated" to one ion family (y or b, fragment charge 1/2/3) by adding a large
negative offset unless the one-hot ion-type descriptors match.  Inside a gate the unit computes an additive,
piecewise-linear intensity score (position along the peptide, residues flanking the cleaved bond, basic
residues, precursor charge).  Extra gated hinge units bend the position profile.  No fitting: all numbers are
set from textbook knowledge of mobile-proton driven b/y fragmentation.
"""
import numpy as np

M = 100.0   # gate for ion type / fragment charge
MP = 10.0   # gate for precursor charge (must satisfy MP * 4 < M)
Y_KNEE = 6.0
Y_POST = -0.10   # change of slope after the knee (slope before is 0.10 per residue)
Y1_PEN = 0.05
Y_LONG_START = 0.70  # relative length beyond which singly charged y ions fade
Y_LONG_SLOPE = -2.5
Y2_PC = 0.30     # gain of y++ per unit of precursor charge
Y2_BIAS = -0.60  # y++ offset at precursor charge 2
RES_SCALE = 1.0  # contrast of the residue effects relative to the position profile
B_SCALE = 1.0  # overall weight of b ions relative to y ions


# Residue effects on cleavage of the bond, shared by all ion families (scaled per family).
# nside = residue N-terminal to the cleaved bond, cside = residue C-terminal to it.
NSIDE = {
    'D': 0.30, 'E': 0.08, 'H': 0.10, 'I': 0.12, 'L': 0.08, 'V': 0.12, 'M': 0.04, 'F': 0.03, 'Y': 0.03,
    'W': 0.00, 'A': 0.00, 'C': 0.00, 'N': 0.04, 'Q': 0.00, 'S': -0.04, 'T': 0.00, 'K': -0.08, 'R': -0.10,
    'G': -0.12, 'P': -0.35,
}
CSIDE = {
    'P': 0.90, 'G': -0.06, 'A': 0.00, 'S': 0.02, 'T': 0.02, 'D': -0.02, 'E': 0.00, 'H': 0.05, 'C': 0.00,
    'N': 0.00, 'Q': 0.00, 'K': 0.00, 'R': 0.00, 'I': 0.00, 'L': 0.00, 'V': 0.00, 'M': 0.00, 'F': 0.00,
    'Y': 0.00, 'W': 0.00,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    W1, b1, W2 = [], [], []

    def unit(terms, bias, out, gate=(), pc_gate=None):
        """relu(bias + sum terms + M*(sum(gate)-len(gate)) [+ MP*(pc - pc_gate)]) * out."""
        w = np.zeros(nf)
        bb = bias
        for name, val in terms.items():
            w[idx[name]] += val
        for g in gate:
            w[idx[g]] += M
        bb -= M * len(gate)
        if pc_gate is not None:
            w[idx['precursor_charge']] += MP
            bb -= MP * pc_gate
        W1.append(w)
        b1.append(bb)
        W2.append(out)

    def residues(scale):
        t = {}
        scale = scale * RES_SCALE
        for a, v in NSIDE.items():
            t['nside_' + a] = scale * v
        for a, v in CSIDE.items():
            t['cside_' + a] = t.get('cside_' + a, 0.0) + scale * v
        return t

    # ---------------- singly charged y ions ----------------
    Y = ('ion_is_y', 'frag_charge_is_1')
    t = residues(1.0)
    t.update({'frag_length': 0.10, 'cterm_is_R': 0.05,
              'rest_n_R': -0.20, 'rest_n_H': -0.06, 'rest_n_K': -0.05,
              'frag_n_H': 0.03})
    unit(t, 0.20, 1.0, Y)
    # flatten the rise after y5
    unit({'frag_length': 1.0}, -Y_KNEE, Y_POST, Y)
    # decline for the longest y ions (close to the full peptide)
    unit({'frag_rel_length': 1.0}, -Y_LONG_START, Y_LONG_SLOPE, Y)
    # y1: low-mass, weaker than the trend
    unit({'frag_length': -1.0}, 2.0, -Y1_PEN, Y)
    # higher precursor charge: heavy singly charged y ions lose intensity to y++
    unit({'frag_mz': 0.001}, 0.0, -0.35, Y, pc_gate=3)
    unit({}, 0.0, 0.35, Y, pc_gate=3)

    # ---------------- doubly charged y ions ----------------
    Y2 = ('ion_is_y', 'frag_charge_is_2')
    t = residues(0.6)
    t.update({'frag_rel_length': 0.9, 'precursor_charge': Y2_PC,
              'frag_n_H': 0.12, 'frag_n_K': 0.06, 'frag_n_R': 0.08,
              'rest_n_R': -0.10})
    unit(t, Y2_BIAS - 2 * Y2_PC, 1.0, Y2)

    # ---------------- triply charged y ions ----------------
    Y3 = ('ion_is_y', 'frag_charge_is_3')
    t = residues(0.4)
    t.update({'frag_rel_length': 0.8, 'precursor_charge': 0.30})
    unit(t, -1.0 - 0.90, 1.0, Y3)

    # ---------------- singly charged b ions ----------------
    B = ('ion_is_b', 'frag_charge_is_1')
    t = residues(0.5)
    t.update({'frag_length': -0.03, 'frag_n_R': 0.25, 'frag_n_H': 0.10, 'frag_n_K': 0.06,
              'rest_n_H': -0.03, 'precursor_charge': -0.03})
    unit(t, 0.40, B_SCALE, B)
    # b1 is almost never seen
    unit({'frag_length': -1.0}, 2.0, -1.0, B)
    # longer b ions fade faster
    unit({'frag_rel_length': 1.0}, -0.5, -0.6 * B_SCALE, B)

    # ---------------- doubly charged b ions ----------------
    B2 = ('ion_is_b', 'frag_charge_is_2')
    t = residues(0.3)
    t.update({'frag_rel_length': 0.6, 'precursor_charge': 0.25,
              'frag_n_R': 0.15, 'frag_n_H': 0.10, 'frag_n_K': 0.05})
    unit(t, -0.75 - 0.50, B_SCALE, B2)

    W1 = np.array(W1)
    b1 = np.array(b1)
    W2 = np.array(W2)[None, :]
    return {
        'W0': np.zeros((1, nf)),
        'b': np.zeros(1),
        'W1': W1,
        'b1': b1,
        'W2': W2,
    }
