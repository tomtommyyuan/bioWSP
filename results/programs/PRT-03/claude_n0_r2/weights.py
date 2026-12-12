"""Hand-set fragment-ion intensity model for HCD (NCE 28) spectra of tryptic peptides.

Structure: one hidden ReLU layer whose units are *gated* by ion class
(y/b x fragment charge 1/2/3). Each unit is relu(L(x) + M*(gate - n_gate)), where the
gate is a sum of 0/1 indicator features (ion_is_y/b, frag_charge_is_c and, for the
multiplicative copies, one residue feature), so a unit only fires when all its
indicators are 1.

Per class a small "core" of units builds a score: a main unit with a position /
charge-partition / bond score, plus piecewise corrections (short fragments,
y_{n-1}, high m/z, saturation, charge-state crossover). The strongest bond
effects (proline on either side, aspartate N-terminal of the bond) are made
multiplicative: the whole core of a class is copied with the residue indicator
as an extra gate and output weight (factor - 1) times the original, so the class
score is multiplied exactly by the factor when that residue flanks the bond.
No weight was fitted to anything.
"""
import numpy as np

M = 50.0  # gate strength; all class scores stay far below this

# Small additive bond effects (relative to a ~1.0 plateau of the y1+ score).
BOND = {
    'nside_E': 0.15,
    'nside_H': 0.3,    # C-terminal to His
    'nside_N': 0.1,
    'nside_I': 0.15,   # C-terminal to aliphatic / beta-branched residues
    'nside_L': 0.15,
    'nside_V': 0.15,
    'nside_G': -0.25,  # glycine on either side: less favoured
    'cside_G': -0.2,
}
# Strong bond effects, applied as multiplicative factors.
F_PRO_C = 2.5   # cleavage N-terminal to proline (cside_P)
F_PRO_N = 0.4   # cleavage C-terminal to proline (nside_P)
F_ASP_N = 1.5   # cleavage C-terminal to aspartate (nside_D)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)

    def expand(coefs):
        """Turn a dict over features and pseudo-features into a weight vector and bias."""
        w = np.zeros(nf)
        b = 0.0
        for name, v in coefs.items():
            if name == 'const':
                b += v
            elif name == 'bond':
                for f, bv in BOND.items():
                    w[idx[f]] += v * bv
            elif name == 'z':
                w[idx['precursor_charge']] += v
            elif name == 'k':
                w[idx['frag_length']] += v
            elif name == 'r':
                w[idx['frag_rel_length']] += v
            elif name == 'm':  # complement length n - k
                w[idx['peptide_length']] += v
                w[idx['frag_length']] -= v
            elif name == 'mz':
                w[idx['frag_mz']] += v
            elif name == 'By':  # basic residues of a y fragment besides its C-terminal K/R
                for f in ('frag_n_R', 'frag_n_K', 'frag_n_H'):
                    w[idx[f]] += v
                for f in ('cterm_is_K', 'cterm_is_R'):
                    w[idx[f]] -= v
            elif name == 'Bb':  # basic residues inside a b fragment
                for f in ('frag_n_R', 'frag_n_K', 'frag_n_H'):
                    w[idx[f]] += v
            elif name == 'Rest':  # basic residues in the rest of the peptide
                for f in ('rest_n_R', 'rest_n_K', 'rest_n_H'):
                    w[idx[f]] += v
            else:
                w[idx[name]] += v
        return w, b

    W1, B1, W2 = [], [], []

    def add(ion, charge, coefs, out, extra_gate=None):
        w, b = expand(coefs)
        gates = [f'ion_is_{ion}', f'frag_charge_is_{charge}'] + ([extra_gate] if extra_gate else [])
        for g in gates:
            w[idx[g]] += M
        b -= M * len(gates)
        W1.append(w)
        B1.append(b)
        W2.append(out)

    def emit(ion, charge, core, mults):
        """core: list of (coefs, out). mults: list of (feature, factor, n_units_to_copy)."""
        for coefs, out in core:
            add(ion, charge, coefs, out)
        for feat, factor, ncopy in mults:
            for coefs, out in core[:ncopy]:
                add(ion, charge, coefs, out * (factor - 1.0), extra_gate=feat)

    # ---------------- y ions, charge 1 ----------------
    y1 = [
        ({'const': 1.0, 'bond': 1.0, 'r': 0.4, 'k': 0.01, 'By': -0.15}, 1.0),
        ({'const': 2.0, 'k': -1.0}, 0.25),     # with next: y1 -0.75, y2 -0.5
        ({'const': 3.0, 'k': -1.0}, -0.5),
        ({'const': 2.0, 'm': -1.0}, -0.6),     # y_{n-1}: b1 does not form
        # higher precursor charge: long y fragments carry 2+ instead of 1+
        ({'const': -2.0, 'r': 1.0, 'z': 0.5}, -2.0),
        ({'const': -1.2, 'mz': 0.001}, -0.5),  # very high m/z
    ]
    emit('y', 1, y1, [('cside_P', F_PRO_C, 6), ('nside_P', F_PRO_N, 6), ('nside_D', F_ASP_N, 6)])

    # ---------------- b ions, charge 1 ----------------
    b1 = [
        ({'const': 0.42, 'bond': 0.4, 'k': -0.035, 'Bb': 0.3, 'cterm_is_K': 0.08}, 1.0),
        ({'const': 2.0, 'k': -1.0}, -1.3),     # b1 absent
        ({'const': 3.0, 'k': -1.0}, 0.15),     # b2 enhanced
        ({'const': -2.05, 'r': 1.0, 'z': 0.5}, -1.0),
        ({'const': -1.0, 'mz': 0.001}, -0.3),
    ]
    emit('b', 1, b1, [('cside_P', F_PRO_C, 5), ('nside_P', F_PRO_N, 5), ('nside_D', F_ASP_N, 5)])

    # ---------------- y ions, charge 2 ----------------
    y2main = {'const': -1.25 - 0.75 * 2, 'bond': 0.8, 'r': 1.0, 'k': 0.04, 'z': 0.75,
              'By': 0.45, 'Rest': -0.15, 'nside_P': -0.5, 'nside_D': 0.3}
    y2cap = dict(y2main); y2cap['const'] -= 1.3
    y2 = [
        (y2main, 1.0),
        (y2cap, -1.0),                          # saturate
        ({'const': 4.0, 'k': -1.0}, -0.3),      # short 2+ fragments
        ({'const': 2.0, 'm': -1.0}, -0.3),
        ({'const': -2.9, 'r': 1.0, 'z': 0.5}, -1.0),  # very high z: 3+ instead
    ]
    emit('y', 2, y2, [('cside_P', F_PRO_C, 2)])

    # ---------------- b ions, charge 2 ----------------
    b2main = {'const': -1.5 - 0.6 * 2, 'bond': 0.4, 'r': 0.9, 'k': 0.03, 'z': 0.6, 'Bb': 0.5,
              'Rest': -0.1, 'nside_P': -0.3, 'nside_D': 0.15}
    b2cap = dict(b2main); b2cap['const'] -= 0.8
    b2 = [
        (b2main, 1.0),
        (b2cap, -1.0),
        ({'const': 5.0, 'k': -1.0}, -0.3),
    ]
    emit('b', 2, b2, [('cside_P', F_PRO_C, 2)])

    # ---------------- y ions, charge 3 ----------------
    y3main = {'const': -1.7 - 0.8 * 3, 'bond': 0.6, 'r': 1.0, 'k': 0.03, 'z': 0.8, 'By': 0.4,
              'cside_P': 0.5, 'nside_P': -0.4, 'nside_D': 0.2}
    y3cap = dict(y3main); y3cap['const'] -= 1.2
    emit('y', 3, [(y3main, 1.0), (y3cap, -1.0), ({'const': 6.0, 'k': -1.0}, -0.3)], [])

    # ---------------- b ions, charge 3 ----------------
    b3main = {'const': -2.0 - 0.7 * 3, 'bond': 0.3, 'r': 0.8, 'k': 0.03, 'z': 0.7, 'Bb': 0.4,
              'cside_P': 0.3, 'nside_P': -0.3}
    b3cap = dict(b3main); b3cap['const'] -= 0.6
    emit('b', 3, [(b3main, 1.0), (b3cap, -1.0), ({'const': 7.0, 'k': -1.0}, -0.3)], [])

    H = len(W1)
    assert H <= 64, H
    return {
        'W0': np.zeros((1, nf)),
        'b': np.zeros(1),
        'W1': np.array(W1),
        'b1': np.array(B1),
        'W2': np.array(W2).reshape(1, H),
    }
