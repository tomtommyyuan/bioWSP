import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# kcal/mol per A^2 of effective buried surface lost, by wild-type residue.
# Ordered after alanine-scanning hot-spot statistics (Trp > Tyr ~ Asp ~ Ile > Arg ~ Phe ~ Leu ...),
# kept modest because the target is scored by MAE (conditional median < mean for this right-skewed target).
SLOPE = {
    "W": 0.017, "Y": 0.015, "D": 0.015, "I": 0.013, "R": 0.012, "F": 0.012,
    "L": 0.011, "H": 0.011, "M": 0.010, "C": 0.011, "N": 0.010, "P": 0.010,
    "Q": 0.009, "E": 0.009, "V": 0.009, "K": 0.008, "T": 0.008, "S": 0.007,
    "G": 0.007, "A": 0.007,
}

# Conservative pairs: much of the wild-type side chain's interaction is kept.
CONSERVATIVE = [
    ("D", "E"), ("D", "N"), ("E", "Q"), ("K", "R"), ("N", "Q"), ("S", "T"),
    ("F", "Y"), ("F", "W"), ("Y", "W"), ("I", "L"), ("I", "V"), ("L", "M"),
    ("L", "V"), ("I", "M"), ("V", "T"), ("H", "Y"), ("H", "N"), ("Q", "K"),
    ("E", "K"), ("M", "F"), ("L", "F"),
]
CONS = set(CONSERVATIVE) | {(b, a) for a, b in CONSERVATIVE}
POS = set("KR")
NEG = set("DE")


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    M = 1000.0  # gate constant (much larger than any buried-surface value)

    W1, b1, W2 = [], [], []

    # One gated unit per wild-type residue:
    #   relu(buried - 0.3*bound - 5 + shift(wt, mut)) * slope(wt)   if wt residue matches, else 0
    # 'buried - 0.3*bound' rewards residues that are fully buried by the partner (O-ring idea).
    for a in AA:
        w = np.zeros(n)
        w[idx["sasa_buried_A2"]] = 1.0
        w[idx["sasa_bound_A2"]] = -0.3
        w[idx["wt_" + a]] = M
        bias = -M - 5.0
        for m in AA:
            if m == a:
                continue
            if m == "A":
                s = 0.0
            elif (a, m) in CONS:
                s = -35.0
            elif m == "G":
                s = 10.0
            elif m == "P":
                s = 25.0
            elif (a in POS and m in NEG) or (a in NEG and m in POS):
                s = 15.0
            else:
                s = 0.0
            w[idx["mut_" + m]] = s
        W1.append(w)
        b1.append(bias)
        W2.append(SLOPE[a])

    # Long-range electrostatics: removing a charged residue near the interface.
    w = np.zeros(n)
    w[idx["min_dist_partner_A"]] = -1.0
    for a in "DEKR":
        w[idx["wt_" + a]] = M
    W1.append(w)
    b1.append(10.0 - M)
    W2.append(0.03)

    # Mutations to proline / glycine at the interface cost backbone freedom: small extra term
    # gated on contact (partner atoms within 5 A).
    for m, c in (("P", 0.03), ("G", 0.015)):
        w = np.zeros(n)
        w[idx["partner_atoms_5A"]] = 1.0
        w[idx["mut_" + m]] = M
        W1.append(w)
        b1.append(-M)
        W2.append(c)

    W0 = np.zeros((1, n))
    b = np.array([0.08])

    return {
        "W0": W0,
        "b": b,
        "W1": np.array(W1),
        "b1": np.array(b1),
        "W2": np.array(W2).reshape(1, -1),
    }
