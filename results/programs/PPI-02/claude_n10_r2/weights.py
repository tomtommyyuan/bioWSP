"""Hand-written ddG model for single substitutions at human protein-protein interfaces.

prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)

Idea (no fitting; all constants from prior knowledge of interface energetics):
  * A substitution only matters much if the residue sits in the interface.  An
    "interface burial score" z (in A^2-equivalents) is built from the surface the
    partner buries, the number of partner atoms in contact, and is reduced when
    the residue stays solvent exposed in the complex (O-ring idea: hot spots are
    occluded from solvent).
  * The energetic cost per unit of burial depends on what is removed: Trp, Tyr,
    Arg (and buried Ile/Leu/Phe, Asp) are the classic alanine-scan hot spots;
    Ser/Thr/Gln/Lys/Glu/Pro are usually cooler.  One gated ReLU unit per
    wild-type residue (separately for X->Ala and X->non-Ala) gives
    ddG = k_wt * relu(z), only active for that residue type.
  * Non-alanine substitutions remove part of the side chain only, or replace it
    with something that may re-make contacts; they get a reduced slope plus small
    mutant-specific offsets (Gly / Pro backbone penalties, charge reversals).
  * Charged residues get a small extra term for long-range electrostatics that
    decays with distance from the partner.
  * A small positive intercept: even residues near the interface are on average
    slightly destabilising for binding when mutated.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# kcal/mol per A^2 of burial score for X -> Ala
K_ALA = {
    "W": 0.017, "Y": 0.015, "R": 0.013, "F": 0.013, "I": 0.013, "L": 0.012,
    "M": 0.011, "H": 0.011, "D": 0.012, "E": 0.009, "K": 0.009, "N": 0.010,
    "Q": 0.009, "P": 0.008, "T": 0.008, "S": 0.006, "V": 0.011, "C": 0.011,
    "G": 0.008, "A": 0.006,
}

# overall shrink toward the (positive) median for an MAE objective
SCALE = 1.15
NONALA_FRAC = 0.6
INTERCEPT = 0.12

# extra offsets for the new residue (kcal/mol), applied regardless of burial
MUT_OFFSET = {
    "G": 0.25, "P": 0.5, "A": 0.0,
}

# long-range electrostatics for removing a charged residue
CHARGED = {"D": 0.25, "E": 0.25, "K": 0.2, "R": 0.25}

BIG = 1000.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)

    def zrow():
        r = np.zeros(n)
        r[idx["sasa_buried_A2"]] = 0.8
        r[idx["partner_atoms_5A"]] = 1.5
        r[idx["sasa_bound_A2"]] = -0.15
        return r, -5.0

    W1, b1, W2 = [], [], []

    # X -> Ala units, and X -> non-Ala units
    for aa in AA:
        k = K_ALA[aa]
        # Ala mutant
        if aa != "A":
            r, c = zrow()
            r[idx["wt_" + aa]] += BIG
            r[idx["mut_A"]] += BIG
            W1.append(r); b1.append(c - 2 * BIG); W2.append(SCALE * k)
        # non-Ala mutant
        r, c = zrow()
        r[idx["wt_" + aa]] += BIG
        r[idx["mut_A"]] -= BIG
        W1.append(r); b1.append(c - BIG); W2.append(SCALE * NONALA_FRAC * k)

    # electrostatics: relu(1 - (d - 4)/8) for charged wild type residues
    for aa, amp in CHARGED.items():
        r = np.zeros(n)
        r[idx["min_dist_partner_A"]] = -1.0 / 8.0
        r[idx["wt_" + aa]] += BIG
        W1.append(r); b1.append(1.0 + 4.0 / 8.0 - BIG); W2.append(SCALE * amp)

    # charge reversal (|d_formal_charge| = 2) near the interface: relu(dq-1)+relu(-dq-1)
    for sgn in (1.0, -1.0):
        r = np.zeros(n)
        r[idx["d_formal_charge"]] = sgn
        W1.append(r); b1.append(-1.0); W2.append(0.3)

    W0 = np.zeros((1, n))
    for aa, off in MUT_OFFSET.items():
        W0[0, idx["mut_" + aa]] += off

    return {
        "W0": W0,
        "b": np.array([INTERCEPT]),
        "W1": np.array(W1),
        "b1": np.array(b1),
        "W2": np.array(W2).reshape(1, -1),
    }
