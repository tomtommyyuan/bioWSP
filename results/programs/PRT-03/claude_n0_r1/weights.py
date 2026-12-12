"""Hand-set model of HCD (NCE 28) fragment-ion intensities of tryptic peptides.

Structure: every hidden unit is gated by the ion type (b / y) and, where relevant, by the
fragment charge, using a large negative weight on the one-hot indicators that do not match.
Because exactly one ion-type and exactly one charge indicator is 1 for every ion that can exist,
the gate is exact.  Inside the gate each unit is a linear score in the length, charge and residue
descriptors, so relu(score) behaves like a clipped "propensity" of that ion class.  A few
penalty units (negative output weights) carve the position shape: no b1, weak y1/y2, weak
y(n-1), and the move of long fragments from charge 1 to higher charges at high precursor charge.
No number here was fitted to data.
"""
import numpy as np

M = 50.0  # gate strength

# Bond (cleavage-site) effects, in intensity units of a mid-sequence y+ ion (~0.55).
BOND_Y = {
    "cside_P": 0.50,   # cleavage N-terminal to Pro: dominant y ions
    "nside_P": -0.25,  # cleavage C-terminal to Pro: suppressed
    "nside_D": 0.25,   # Asp effect (C-terminal to Asp)
    "nside_E": 0.08,
    "nside_H": 0.10,
    "nside_G": -0.08,
    "cside_G": -0.05,
    "nside_I": 0.05,
    "nside_V": 0.05,
    "nside_L": 0.03,
}
BOND_B = {
    "cside_P": 0.15,
    "nside_P": -0.20,
    "nside_D": 0.12,
    "nside_E": 0.04,
    "nside_H": 0.10,
    "nside_G": -0.08,
    "nside_I": 0.03,
    "nside_V": 0.03,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    units = []  # (weight vector, bias, output weight)

    def unit(ion=None, charge=None, w=None, bias=0.0, out=1.0, bond=None, bond_scale=1.0):
        v = np.zeros(nf)
        if ion == "y":
            v[idx["ion_is_b"]] -= M
        elif ion == "b":
            v[idx["ion_is_y"]] -= M
        if charge is not None:
            for c in (1, 2, 3):
                if c != charge:
                    v[idx["frag_charge_is_%d" % c]] -= M
        for k, val in (w or {}).items():
            v[idx[k]] += val
        if bond:
            for k, val in bond.items():
                v[idx[k]] += bond_scale * val
        units.append((v, float(bias), float(out)))

    z = "precursor_charge"
    rel = "frag_rel_length"
    f = "frag_length"
    L = "peptide_length"

    # Extra basic residues in a y fragment beyond its C-terminal K/R.
    def y_extra_basic(a, ah):
        return {"frag_n_R": a, "frag_n_K": a, "frag_n_H": ah, "cterm_is_K": -a, "cterm_is_R": -a}

    def y_rest_basic(a, ah):
        return {"rest_n_R": a, "rest_n_K": a, "rest_n_H": ah}

    def b_frag_basic(a, ah):
        return {"frag_n_R": a, "frag_n_K": a, "frag_n_H": ah}

    # Basic residues in the rest of a b ion beyond the peptide's C-terminal K/R.
    def b_rest_extra_basic(a, ah):
        return {"rest_n_R": a, "rest_n_K": a, "rest_n_H": ah, "cterm_is_K": -a, "cterm_is_R": -a}

    def merge(*ds):
        out = {}
        for d in ds:
            for k, v in d.items():
                out[k] = out.get(k, 0.0) + v
        return out

    # ---------------- y ions ----------------
    # y+ : main propensity, mildly rising with fragment length; R C-terminus favours y.
    unit("y", 1, merge({rel: 0.15, "cterm_is_R": 0.08}), bias=0.50, bond=BOND_Y)
    # y+ that are long at high precursor charge carry a second proton instead.
    unit("y", 1, merge({z: 0.6, rel: 1.0}, y_extra_basic(0.3, 0.2), y_rest_basic(-0.3, -0.2)),
         bias=-1.2 - 1.0, out=-0.8)
    # y2+ : needs a long fragment and a mobile proton (precursor 3+ or extra basic residue).
    unit("y", 2, merge({z: 0.9, rel: 1.0}, y_extra_basic(0.3, 0.2), y_rest_basic(-0.25, -0.12)),
         bias=-1.2 - 1.8, bond=BOND_Y, bond_scale=0.8)
    # Damp the growth with precursor charge beyond 3+ (cancels 0.6 of the 0.9 per charge).
    unit("y", 2, {z: 0.6}, bias=-1.8, out=-1.0)
    # y2+ that are long at precursor 4+ and above become y3+.
    unit("y", 2, {z: 0.6, rel: 1.0}, bias=-1.8 - 1.0, out=-1.0)
    # y3+ : precursor 4+ and above, long fragments.
    unit("y", 3, merge({z: 0.65, rel: 1.25}, y_extra_basic(0.4, 0.3), y_rest_basic(-0.3, -0.15)),
         bias=-1.4 - 1.95, bond=BOND_Y, bond_scale=0.6)
    # Short y ions (y1, y2) are weaker than mid-sequence ones: relu(3 - f).
    unit("y", None, {f: -1.0}, bias=3.0, out=-0.15)
    # y(n-1): its partner would be b1, a rare cleavage: relu(2 - (L - f)).
    unit("y", None, {f: 1.0, L: -1.0}, bias=2.0, out=-0.40)

    # ---------------- b ions ----------------
    # b+ : b2 strongest, decreasing with length; basic residues inside the b fragment help.
    unit("b", 1, merge({f: -0.03, "cterm_is_K": 0.08}, b_frag_basic(0.25, 0.15),
                       b_rest_extra_basic(-0.1, -0.05)), bias=0.45, bond=BOND_B)
    # long b+ at high precursor charge become b2+.
    unit("b", 1, merge({z: 0.6, rel: 1.0}, b_frag_basic(0.3, 0.2), b_rest_extra_basic(-0.3, -0.2)),
         bias=-1.2 - 1.0, out=-0.6)
    # b2+ : long b fragments at precursor 3+, much helped by internal basic residues.
    unit("b", 2, merge({z: 0.8, rel: 0.9}, b_frag_basic(0.3, 0.2), b_rest_extra_basic(-0.25, -0.12)),
         bias=-1.5 - 1.6, bond=BOND_B, bond_scale=0.6)
    unit("b", 2, {z: 0.6}, bias=-1.8, out=-1.0)
    unit("b", 2, {z: 0.6, rel: 1.0}, bias=-1.8 - 1.0, out=-0.8)
    # b3+ : rare.
    unit("b", 3, merge({z: 0.6, rel: 1.0}, b_frag_basic(0.3, 0.2)), bias=-1.6 - 1.8,
         bond=BOND_B, bond_scale=0.4)
    # b1 is essentially never observed: relu(2 - f), strongly negative.
    unit("b", None, {f: -1.0}, bias=2.0, out=-3.0)

    H = len(units)
    W1 = np.stack([u[0] for u in units])
    b1 = np.array([u[1] for u in units])
    W2 = np.array([[u[2] for u in units]])
    n_out = len(classes)
    assert n_out == 1 and 1 <= H <= 64
    return {
        "W0": np.zeros((1, nf)),
        "b": np.zeros(1),
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
