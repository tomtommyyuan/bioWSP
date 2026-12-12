import numpy as np

# Hand-set model of interface ddG (kcal/mol, positive = weaker binding).
#
# Idea: ddG of a single substitution is dominated by how much of the wild-type side
# chain is buried by the partner, scaled by how "hot" that residue type usually is in
# alanine-scanning data (Trp, Tyr, Arg, Asp, Ile are the classic hot spots; Ser, Thr,
# Gln, Ala are rarely hot).  Residues buried in the O-ring sense (buried and not left
# exposed in the complex) count extra.  Charged residues near (not only in) the
# interface lose some long-range electrostatics.  Residues away from the interface
# sit at a small positive baseline.

AA = "ACDEFGHIKLMNPQRSTVWY"

# per-residue-type multiplier of the burial slope (relative to 1.0)
HOT = {
    "W": 1.45, "Y": 1.25, "R": 1.25, "D": 1.35, "I": 1.10, "F": 1.05,
    "L": 0.95, "K": 0.95, "E": 1.00, "H": 1.05, "M": 0.90, "N": 1.00,
    "P": 0.85, "V": 0.85, "Q": 0.80, "T": 0.75, "S": 0.70, "G": 0.90,
    "C": 1.00, "A": 0.60,
}

BASE_SLOPE = 0.0085    # kcal/mol per A^2 of side-chain surface buried by the partner
BURY_OFFSET = 5.0       # A^2 below which burial is treated as noise
GATE = 300.0            # big constant used to switch units on/off with one-hot inputs


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    b = np.array([0.12])
    rows, b1, w2 = [], [], []

    def unit(coefs, bias, out):
        r = np.zeros(n)
        for k, v in coefs.items():
            r[idx[k]] += v
        rows.append(r)
        b1.append(bias)
        w2.append(out)

    # 1) per-wild-type burial units: relu(buried - offset) only when wt == X
    for a in AA:
        unit({"sasa_buried_A2": 1.0, "wt_" + a: GATE}, -BURY_OFFSET - GATE,
             BASE_SLOPE * HOT[a])

    # 2) O-ring / core bonus: buried well beyond what stays exposed in the complex
    unit({"sasa_buried_A2": 1.0, "sasa_bound_A2": -2.0}, -15.0, 0.0030)

    # 3) contact proximity (short-range packing, also catches backbone-level contacts)
    unit({"min_dist_partner_A": -1.0}, 6.5, 0.035)

    # 4) close partner contacts count
    unit({"partner_atoms_5A": 1.0}, -4.0, 0.008)

    # 5) charged wild type close to the partner: electrostatic loss reaching beyond burial
    charged = {"wt_D": GATE, "wt_E": GATE, "wt_K": GATE, "wt_R": GATE,
               "min_dist_partner_A": -1.0}
    unit(charged, 10.0 - GATE, 0.025)

    # 6) non-alanine replacement keeps part of the side chain: reduce burial slope
    unit({"sasa_buried_A2": 1.0, "mut_A": -GATE}, -BURY_OFFSET, -0.0040)

    # 7) proline or glycine introduced at the interface: backbone disruption
    unit({"sasa_buried_A2": 1.0, "mut_P": GATE, "mut_G": GATE}, -BURY_OFFSET - GATE, 0.005)

    # 8) larger side chain forced into a well-buried site: possible clash
    unit({"d_sidechain_heavy_atoms": 1.0, "sasa_buried_A2": 0.02, "sasa_bound_A2": -0.02},
         -1.0, 0.08)

    # small linear terms
    # loss of hydrophobicity is mildly destabilising only at the interface; handled via
    # HOT.  Gains in charge of same sign as nothing known: no term.
    W0[0, idx["mut_G"]] += 0.10
    W0[0, idx["mut_P"]] += 0.15

    W1 = np.array(rows)
    return {
        "W0": W0,
        "b": b,
        "W1": W1,
        "b1": np.array(b1),
        "W2": np.array(w2).reshape(1, -1),
    }
