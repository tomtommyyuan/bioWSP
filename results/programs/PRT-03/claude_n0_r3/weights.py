"""Hand-written fragment-ion intensity model for HCD (NCE 28) spectra of tryptic peptides.

Structure: one hidden layer of gated ReLU units.  Every "class" unit is gated on the ion type
(b / y) and the fragment charge (1, 2, 3) with a large constant M, so that inside its gate it
computes a hand-set additive score (fragmentation knowledge) and outside it is exactly zero.
Extra gated hinge units add piecewise-linear shape in fragment length / relative length and
precursor charge; one ungated unit suppresses ions below the low-m/z end of the scan.
No number here is fitted to data.
"""
import numpy as np

M = 10.0  # gate strength (all scores stay far below this)

AA = "ACDEFGHIKLMNPQRSTVWY"

# Effect on cleavage propensity of the residue on the N-terminal side of the cleaved bond
# (the C-terminal residue of the b fragment).  Asp effect, aliphatic beta-branched residues
# favour cleavage after them; cleavage C-terminal to Pro and Gly is disfavoured.
NSIDE = {
    "A": 0.00, "C": 0.00, "D": 0.16, "E": 0.05, "F": 0.02, "G": -0.10, "H": 0.06,
    "I": 0.08, "K": -0.03, "L": 0.04, "M": 0.01, "N": 0.02, "P": -0.30, "Q": 0.00,
    "R": -0.03, "S": -0.02, "T": 0.01, "V": 0.08, "W": 0.00, "Y": 0.02,
}
# Effect of the residue on the C-terminal side of the bond (first residue of the y fragment).
# Proline effect: cleavage N-terminal to Pro is strongly enhanced.  N-terminal to Gly reduced.
CSIDE = {
    "A": 0.00, "C": 0.00, "D": -0.02, "E": 0.00, "F": 0.00, "G": -0.08, "H": 0.02,
    "I": 0.00, "K": 0.00, "L": 0.00, "M": 0.00, "N": 0.00, "P": 0.60, "Q": 0.00,
    "R": 0.00, "S": 0.02, "T": 0.01, "V": 0.00, "W": 0.00, "Y": 0.00,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    F = len(features)
    rows, biases, outs = [], [], []

    def vec(terms):
        v = np.zeros(F)
        for name, w in terms.items():
            v[idx[name]] += w
        return v

    def bond(scale, p_scale=None):
        """Shared bond-residue terms, scaled per ion class."""
        t = {}
        for a in AA:
            t["nside_" + a] = scale * NSIDE[a]
            t["cside_" + a] = scale * CSIDE[a]
        if p_scale is not None:
            t["cside_P"] = p_scale
        return t

    def unit(gates, terms, bias, out):
        """out * relu(score + M*(sum(gates) - len(gates)))"""
        v = vec(terms)
        for g in gates:
            v[idx[g]] += M
        rows.append(v)
        biases.append(bias - M * len(gates))
        outs.append(out)

    def merge(*ds):
        r = {}
        for d in ds:
            for k, w in d.items():
                r[k] = r.get(k, 0.0) + w
        return r

    Y1 = ["ion_is_y", "frag_charge_is_1"]
    Y2 = ["ion_is_y", "frag_charge_is_2"]
    Y3 = ["ion_is_y", "frag_charge_is_3"]
    B1 = ["ion_is_b", "frag_charge_is_1"]
    B2 = ["ion_is_b", "frag_charge_is_2"]
    B3 = ["ion_is_b", "frag_charge_is_3"]
    z = "precursor_charge"
    r = "frag_rel_length"
    L = "frag_length"
    n = "peptide_length"

    # basic residues in the other part pull protons away from this fragment; in this part they hold them
    y_basic = {"rest_n_R": -0.12, "rest_n_K": -0.05, "rest_n_H": -0.04}
    b_basic = {"frag_n_R": 0.25, "frag_n_K": 0.10, "frag_n_H": 0.06,
               "rest_n_R": -0.04, "cterm_is_K": 0.04}

    # ---------------- y, 1+ : the dominant series ----------------
    unit(Y1, merge(bond(1.0), y_basic), 0.42, 1.0)
    # short y ions (y1, y2) weaker
    unit(Y1, {L: -0.16}, 0.16 * 3, -1.0)
    # y(n-1) (complement of the unstable b1) weaker
    unit(Y1, {n: -0.25, L: 0.25}, 0.25 * 2, -1.0)
    # for precursors >= 3+ the long y ions move to 2+ (soft AND of long fragment and high charge)
    unit(Y1, {r: 0.6, z: 0.36}, -0.6 * 0.4 - 0.36 * 3, -1.0)

    # ---------------- y, 2+ ----------------
    unit(Y2, merge(bond(0.6, p_scale=0.3),
                   {r: 0.6, z: 0.6, "frag_n_H": 0.10, "frag_n_R": 0.06, "frag_n_K": 0.04,
                    "rest_n_R": -0.08, "rest_n_K": -0.03}),
         -0.6 * 0.25 - 0.6 * 3 - 0.05, 1.0)
    # need several residues to carry two charges
    unit(Y2, {L: -0.12}, 0.12 * 5, -1.0)
    # for >= 4+ precursors the longest y ions move on to 3+
    unit(Y2, {r: 0.6, z: 0.4}, -0.6 * 0.5 - 0.4 * 4, -1.0)

    # ---------------- y, 3+ ----------------
    unit(Y3, merge(bond(0.4, p_scale=0.2),
                   {r: 0.6, z: 0.4, "frag_n_H": 0.08, "frag_n_R": 0.05, "frag_n_K": 0.03}),
         -0.6 * 0.4 - 0.4 * 4 - 0.03, 1.0)
    unit(Y3, {L: -0.06}, 0.06 * 9, -1.0)

    # ---------------- b, 1+ ----------------
    unit(B1, merge(bond(0.35, p_scale=0.15), b_basic, {L: -0.035}), 0.22 + 0.035 * 2, 1.0)
    # b1 essentially never observed
    unit(B1, {L: -1.0}, 2.0, -1.0)
    # flatten the decrease beyond b5
    unit(B1, {L: 0.025}, -0.025 * 5, 1.0)
    # long b ions of >=3+ precursors move to 2+
    unit(B1, {r: 0.4, z: 0.28}, -0.4 * 0.3 - 0.28 * 3, -1.0)

    # ---------------- b, 2+ ----------------
    unit(B2, merge(bond(0.3, p_scale=0.12),
                   {r: 0.35, z: 0.25, "frag_n_R": 0.15, "frag_n_K": 0.08, "frag_n_H": 0.08}),
         -0.35 * 0.3 - 0.25 * 3 - 0.01, 1.0)
    unit(B2, {L: -0.08}, 0.08 * 5, -1.0)

    # ---------------- b, 3+ ----------------
    unit(B3, merge(bond(0.2, p_scale=0.08),
                   {r: 0.3, z: 0.18, "frag_n_R": 0.10, "frag_n_K": 0.05, "frag_n_H": 0.05}),
         -0.3 * 0.4 - 0.18 * 4 - 0.02, 1.0)
    unit(B3, {L: -0.05}, 0.05 * 9, -1.0)

    # ---------------- low-m/z end of the scan ----------------
    unit([], {"frag_mz": -0.03}, 0.03 * 115.0, -1.0)

    W1 = np.array(rows)
    b1 = np.array(biases)
    W2 = np.array(outs)[None, :]
    return {
        "W0": np.zeros((1, F)),
        "b": np.zeros(1),
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
