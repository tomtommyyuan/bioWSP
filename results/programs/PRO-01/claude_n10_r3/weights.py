import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# Hydrophobicity as seen in signal-peptide h-regions (Leu-dominated; charges strongly disfavoured).
HYD = {
    "L": 1.0, "I": 0.9, "F": 0.9, "V": 0.8, "M": 0.6, "W": 0.6, "A": 0.5, "C": 0.5,
    "G": 0.05, "Y": 0.1, "T": 0.0, "S": -0.1, "P": -0.4, "H": -0.6,
    "N": -0.9, "Q": -0.9, "D": -1.6, "E": -1.6, "K": -1.5, "R": -1.5,
}

# Signal peptidase I cleavage site preferences (von Heijne -3/-1 rule).
M3 = {"A": 1.0, "V": 0.7, "S": 0.6, "T": 0.5, "G": 0.5, "C": 0.6, "L": 0.4, "I": 0.4}
M1 = {"A": 1.2, "G": 0.9, "S": 0.8, "C": 0.8, "T": 0.4, "Q": 0.1}
BAD13 = {"P": -1.0, "D": -0.8, "E": -0.8, "K": -0.8, "R": -0.8, "F": -0.6, "W": -0.8,
         "Y": -0.6, "H": -0.5, "N": -0.3}


def vec(d, default=0.0):
    return np.array([d.get(a, default) for a in AA], dtype=float)


def build(features, classes):
    hyd = vec(HYD)
    filters = []

    # 1) h-region: hydrophobic core of ~10 residues located near the N-terminus.
    w = 10
    filters.append(dict(weight=np.tile(hyd, (w, 1)), bias=-3.0, pool="max", start=0, end=36))
    # early h-region (short n-region is typical for signal peptides)
    filters.append(dict(weight=np.tile(hyd, (w, 1)), bias=-3.0, pool="max", start=0, end=16))

    # 2) h-region + c-region + cleavage site: 7 hydrophobic, 3 neutral/polar c-region,
    #    then -3, -2, -1, +1.
    rows = [hyd * 0.6 for _ in range(7)]
    creg = vec({"G": 0.2, "S": 0.2, "T": 0.1, "P": 0.2, "A": 0.1, "Q": 0.1, "N": 0.1,
                "D": -0.3, "E": -0.3, "K": -0.4, "R": -0.3})
    rows += [creg] * 3
    m3 = vec(M3) + vec(BAD13)
    m2 = vec({"P": -0.3, "D": 0.0})
    m1 = vec(M1) + vec(BAD13) + vec({"V": -0.3, "L": -0.5, "I": -0.5, "M": -0.3})
    p1 = vec({"P": -1.0})
    rows += [m3, m2, m1, p1]
    filters.append(dict(weight=np.array(rows), bias=-3.0, pool="max", start=0, end=36))

    # same with a shorter c-region (1 residue)
    rows2 = [hyd * 0.6 for _ in range(8)] + [creg] + [m3, m2, m1, p1]
    filters.append(dict(weight=np.array(rows2), bias=-3.0, pool="max", start=0, end=38))

    # 3) n-region: positive charge near the N-terminus, no acidic residues.
    nreg = vec({"K": 0.5, "R": 0.5, "D": -0.5, "E": -0.5})
    filters.append(dict(weight=np.tile(nreg, (6, 1)), bias=0.0, pool="max", start=1, end=2))

    # 4) Transmembrane anchor: a very long hydrophobic stretch (signal anchor / TM), not cleaved SP.
    w = 18
    filters.append(dict(weight=np.tile(hyd, (w, 1)), bias=-10.5, pool="max", start=0, end=53))

    # 5) Mitochondrial presequence-like: many Arg/Lys and no acidic residues in the first 20.
    mito = vec({"R": 0.5, "K": 0.3, "H": 0.1, "D": -0.6, "E": -0.6})
    filters.append(dict(weight=np.tile(mito, (20, 1)), bias=-1.2, pool="max", start=1, end=2))

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = [0.2, 1.0, 0.9, 0.9, 0.4, -2.5, -1.0]
    b = np.zeros(2)
    return dict(filters=filters, V=V, b=b)
