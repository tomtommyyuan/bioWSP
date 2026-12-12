"""Hand-written model of HCD (NCE 28) fragment-ion intensities of tryptic peptides.

Structure
---------
Each ion class (y/b x fragment charge 1/2/3) gets its own *log-intensity* score s(x), a linear
function of the descriptors written down by hand.  The score is turned into an intensity with a
piecewise-linear approximation of exp(s) built from ReLU knots, and every class is switched on
only for its own ions by a large negative "gate" term added inside the ReLU (the gate is 0 for
ions of the class and -M otherwise).  For singly charged fragments, separate scores are used for
2+ precursors (one mobile proton or none) and for 3+ and higher precursors (mobile protons, long
fragments go to 2+): the 2+ chain is gated on precursor_charge == 2, the >=3+ chain is an
ungated chain minus an exact copy gated on precursor_charge == 2.
A few extra additive ReLU units remove ions that are almost never seen (b1, low m/z, y1/y2
damping, very high m/z).
"""
import numpy as np

M = 60.0  # gate strength

# piecewise-linear exp(s): knots and slope increments (interpolates e^s at -2..2, linear above 1)
KNOTS = [-2.0, -1.0, 0.0, 1.0]
_pts = np.exp(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
_slopes = np.diff(_pts)  # slopes of the segments [-2,-1], [-1,0], [0,1], [1,2]
INCR = list(np.diff(np.concatenate([[0.0], _slopes])))


def _residue_effects(kind, mobile):
    """Bond-cleavage propensities (log units) from the residues flanking the cleaved bond."""
    d = {}
    # cleavage C-terminal to the residue (residue on the N-terminal side of the bond)
    nside = {
        'D': 0.9 if not mobile else 0.45,  # aspartic acid effect, strongest without mobile proton
        'E': 0.35 if not mobile else 0.15,
        'H': 0.3,
        'N': 0.1,
        'I': 0.25, 'V': 0.25, 'L': 0.15,
        'F': 0.05, 'Y': 0.05, 'W': 0.0, 'M': 0.05,
        'A': 0.0, 'S': 0.0, 'T': 0.05, 'Q': 0.05, 'C': 0.0,
        'G': -0.4,
        'P': -1.3,  # cleavage C-terminal to proline is disfavoured
        'K': -0.1, 'R': -0.2,
    }
    # cleavage N-terminal to the residue (residue on the C-terminal side of the bond)
    cside = {
        'P': 1.7 if kind == 'y' else 0.8,  # proline effect
        'G': -0.3,
        'S': 0.05, 'T': 0.05,
        'D': -0.1, 'E': -0.05,
        'H': 0.05,
    }
    for r, v in nside.items():
        d['nside_' + r] = RES_SCALE * (v if kind == 'y' else 0.8 * v)
    for r, v in cside.items():
        d['cside_' + r] = RES_SCALE * v
    return d


RES_SCALE = 0.85


def _scores():
    """Return list of (name, s_dict, s_const, gate_dict, gate_const, mode).

    mode: 'pc2' gated on precursor 2+, 'pc3' (>=3+, via cancellation), 'all'.
    """
    out = []
    # ---------------- y, charge 1 ----------------
    gy1 = ({'ion_is_y': M, 'frag_charge_is_1': M}, -2 * M)
    s = _residue_effects('y', mobile=False)
    s.update({'frag_rel_length': -0.8, 'frag_mz': 0.0,
              'rest_n_R': -0.6, 'rest_n_K': -0.35, 'rest_n_H': -0.25,
              'frag_n_H': 0.15, 'cterm_is_R': 0.2})
    out.append(('y1_pc2', s, 0.57, gy1, 'pc2'))
    s = _residue_effects('y', mobile=True)
    s.update({'frag_length': -0.07, 'frag_rel_length': -0.6, 'precursor_charge': -0.3,
              'rest_n_R': -0.35, 'rest_n_K': -0.2, 'rest_n_H': -0.15,
              'frag_n_H': 0.05, 'cterm_is_R': 0.1})
    out.append(('y1_pc3', s, 0.2 + 0.9, gy1, 'pc3'))  # +0.9 offsets precursor_charge*-0.3 at 3+
    # ---------------- b, charge 1 ----------------
    gb1 = ({'ion_is_b': M, 'frag_charge_is_1': M}, -2 * M)
    s = _residue_effects('b', mobile=False)
    s.update({'frag_length': -0.22, 'frag_rel_length': -0.4,
              'frag_n_R': 1.2, 'frag_n_K': 0.6, 'frag_n_H': 0.6,
              'cterm_is_R': -0.3})
    out.append(('b1_pc2', s, 0.0, gb1, 'pc2'))
    s = _residue_effects('b', mobile=True)
    s.update({'frag_length': -0.22, 'frag_rel_length': -0.4, 'precursor_charge': -0.3,
              'frag_n_R': 0.6, 'frag_n_K': 0.35, 'frag_n_H': 0.35,
              'cterm_is_R': -0.2})
    out.append(('b1_pc3', s, -0.1 + 0.9, gb1, 'pc3'))
    # ---------------- y, charge 2 ----------------
    gy2 = ({'ion_is_y': M, 'frag_charge_is_2': M}, -2 * M)
    s = _residue_effects('y', mobile=True)
    s.update({'precursor_charge': 1.6, 'frag_length': 0.17, 'frag_rel_length': 0.3,
              'frag_n_H': 0.4, 'frag_n_R': 0.4, 'frag_n_K': 0.4,
              'rest_n_R': -0.4, 'rest_n_K': -0.25, 'rest_n_H': -0.2})
    # frag_n_R/K include the C-terminal residue of the peptide for y ions: remove that
    s['cterm_is_R'] = -0.4
    s['cterm_is_K'] = -0.4
    out.append(('y2', s, -3.6 - 3.2, gy2, 'all'))
    # ---------------- b, charge 2 ----------------
    gb2 = ({'ion_is_b': M, 'frag_charge_is_2': M}, -2 * M)
    s = _residue_effects('b', mobile=True)
    s.update({'precursor_charge': 1.6, 'frag_length': 0.15,
              'frag_n_R': 0.8, 'frag_n_K': 0.5, 'frag_n_H': 0.5})
    out.append(('b2', s, -4.4 - 3.2, gb2, 'all'))
    # ---------------- y, charge 3 ----------------
    gy3 = ({'ion_is_y': M, 'frag_charge_is_3': M}, -2 * M)
    s = _residue_effects('y', mobile=True)
    s.update({'precursor_charge': 1.4, 'frag_length': 0.15,
              'frag_n_H': 0.4, 'frag_n_R': 0.4, 'frag_n_K': 0.4,
              'cterm_is_R': -0.4, 'cterm_is_K': -0.4})
    out.append(('y3', s, -6.0 - 2.8, gy3, 'all'))
    # ---------------- b, charge 3 ----------------
    gb3 = ({'ion_is_b': M, 'frag_charge_is_3': M}, -2 * M)
    s = _residue_effects('b', mobile=True)
    s.update({'precursor_charge': 1.4, 'frag_length': 0.13,
              'frag_n_R': 0.6, 'frag_n_K': 0.4, 'frag_n_H': 0.4})
    out.append(('b3', s, -7.0 - 2.8, gb3, 'all'))
    return out


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    rows, biases, outs = [], [], []

    def vec(d):
        v = np.zeros(n)
        for k, val in d.items():
            v[idx[k]] += val
        return v

    def add(w, b, o):
        rows.append(w)
        biases.append(b)
        outs.append(o)

    pc2_gate_w = vec({'precursor_charge': -M})
    pc2_gate_b = 2 * M

    for name, s, s0, (gd, g0), mode in _scores():
        sw = vec(s)
        gw = vec(gd)
        for t, a in zip(KNOTS, INCR):
            base_w = sw + gw
            base_b = s0 + g0 - t
            if mode == 'all':
                add(base_w, base_b, a)
            elif mode == 'pc2':
                add(base_w + pc2_gate_w, base_b + pc2_gate_b, a)
            elif mode == 'pc3':
                add(base_w, base_b, a)
                add(base_w + pc2_gate_w, base_b + pc2_gate_b, -a)

    # ---------- additive clean-up units ----------
    # b1 ions are essentially never observed
    add(vec({'ion_is_b': M, 'frag_length': -1.0}), -M + 2.0, -4.0)
    # y1 and y2 are weaker than the mid-sized y ions (y1: -0.7, y2: -0.35)
    add(vec({'ion_is_y': M, 'frag_charge_is_1': M, 'frag_length': -1.0}), -2 * M + 3.0, -0.5)
    # y(n-1): its complement b1 is hardly ever formed, so this cleavage is weak
    add(vec({'ion_is_y': M, 'frag_charge_is_1': M, 'peptide_length': -1.0, 'frag_length': 1.0}),
        -2 * M + 2.0, -0.4)
    # below the first mass of the scan (~m/z 110-150) nothing is recorded
    add(vec({'frag_mz': -1.0 / 20.0}), 140.0 / 20.0, -1.0)
    # very high m/z fragments are weak
    add(vec({'frag_mz': 1.0 / 400.0}), -1500.0 / 400.0, -1.0)

    W1 = np.array(rows)
    b1 = np.array(biases)
    W2 = np.array(outs)[None, :]
    assert W1.shape[0] <= 64, W1.shape
    return {
        'W0': np.zeros((1, n)),
        'b': np.zeros(1),
        'W1': W1,
        'b1': b1,
        'W2': W2,
    }
