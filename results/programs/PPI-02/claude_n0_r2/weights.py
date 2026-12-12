import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# kcal/mol per (effective) square angstrom of interface burial lost when the side chain of this
# residue type is truncated to alanine (alanine-scanning hot-spot propensities: W > Y, R > F, I, D ...).
SLOPE = {
    "W": 0.020, "Y": 0.015, "R": 0.013, "F": 0.012, "I": 0.012, "D": 0.011,
    "L": 0.010, "H": 0.010, "M": 0.009, "E": 0.009, "K": 0.008, "N": 0.008,
    "P": 0.008, "Q": 0.007, "V": 0.008, "C": 0.009, "T": 0.006, "S": 0.005,
    "G": 0.005, "A": 0.004,
}
SCALE = 0.85          # shrink toward the conditional median (skewed target, MAE objective)
CAP = 120.0           # effective burial above which a residue adds nothing more (saturation)
RESTORE = 0.4         # fraction of a new side chain's own contribution that it restores
MISMATCH = 0.0025     # per-A^2 penalty for any non-Ala/non-wt side chain placed at the interface
BIG = 1000.0          # gating constant (effective burial is always well below this)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)

    def vec(**kw):
        v = np.zeros(n)
        for k, val in kw.items():
            v[idx[k]] = val
        return v

    # effective interface burial of the wild-type residue
    E = vec(sasa_buried_A2=0.7, partner_atoms_5A=1.5, sasa_bound_A2=-0.25)

    W1, b1, W2 = [], [], []

    # wild-type side-chain loss, gated by residue identity, with saturation
    for a in AA:
        s = SLOPE[a] * SCALE
        gate = vec(**{"wt_" + a: BIG})
        W1.append(E + gate); b1.append(-BIG); W2.append(s)
        W1.append(E + gate); b1.append(-BIG - CAP); W2.append(-s)

    # new side chain: partly restores contacts, but a foreign side chain costs something
    for a in AA:
        if a == "A":
            continue
        if a == "G":
            w = 0.003 * SCALE          # glycine also adds backbone entropy: worse than Ala
        else:
            w = (MISMATCH - RESTORE * SLOPE[a]) * SCALE
        gate = vec(**{"mut_" + a: BIG})
        W1.append(E + gate); b1.append(-BIG); W2.append(w)

    # charge change close to the partner (evolved interfaces are electrostatically complementary)
    W1.append(vec(d_formal_charge=1.0, min_dist_partner_A=-0.1)); b1.append(0.0); W2.append(0.30)
    W1.append(vec(d_formal_charge=-1.0, min_dist_partner_A=-0.1)); b1.append(0.0); W2.append(0.30)

    # proximity to the partner (second-shell / packing effects)
    W1.append(vec(min_dist_partner_A=-1.0)); b1.append(8.0); W2.append(0.03)

    W1 = np.array(W1, dtype=float)
    b1 = np.array(b1, dtype=float)
    W2 = np.array(W2, dtype=float).reshape(1, -1)

    W0 = np.zeros((1, n))
    b = np.array([0.10])
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
