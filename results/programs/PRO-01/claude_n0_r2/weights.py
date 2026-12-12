"""Hand-set convolutional detector of N-terminal secretory (Sec/SPI) signal peptides.

A classical signal peptide has three parts (von Heijne):
  n-region  ~1-5 residues, often carrying a net positive charge (K/R), no acidic residues;
  h-region  ~7-15 residues, a hydrophobic core rich in Leu, also Ala/Val/Ile/Phe;
  c-region  ~3-7 polar residues ending in the "-3,-1 rule" cleavage motif (small,
            neutral residues, typically Ala, at -3 and -1; no Pro at -3..+1).
The cleavage site is at residue 14-46 (median ~22).
Every number here is a constant chosen from that prior knowledge; nothing is fitted.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Signal-peptide h-region propensity (Leu dominant; charged residues strongly excluded).
HYD = {
    "L": 1.0, "I": 0.8, "V": 0.75, "F": 0.8, "A": 0.6, "M": 0.6, "C": 0.55, "W": 0.6,
    "G": 0.1, "Y": 0.1, "T": 0.05, "S": 0.05, "P": -0.3, "H": -0.6, "N": -0.8,
    "Q": -0.8, "D": -1.6, "E": -1.6, "K": -1.4, "R": -1.4,
}
# Kyte-Doolittle / 4.5 hydrophobicity, used for the transmembrane-helix penalty.
KD = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2, "I": 4.5,
    "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8,
    "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}


def vec(d, default=0.0):
    v = np.full(20, default, dtype=float)
    for a, x in d.items():
        v[IDX[a]] = x
    return v


def hyd_filter(width, bias, start, end, pool="max"):
    w = np.tile(vec(HYD), (width, 1))
    return dict(weight=w, bias=float(bias), pool=pool, start=start, end=end)


def cleavage_filter():
    """Covers residues c-13 .. c+1 where c is the first residue of the mature protein.

    j = 0..7   : end of the h-region (hydrophobic)
    j = 8..9   : c-region (polar / Gly / Pro / Ser tolerated, charge mildly disfavoured)
    j = 10     : position -3 (small neutral: A, V, S, C, T, G)
    j = 11     : position -2 (variable, no Pro)
    j = 12     : position -1 (A >> G, S, C, T)
    j = 13     : position +1 (no Pro)
    """
    rows = []
    for _ in range(8):
        rows.append(0.5 * vec(HYD))
    for _ in range(2):
        rows.append(vec({"P": 0.3, "G": 0.3, "S": 0.3, "T": 0.2, "A": 0.2, "L": 0.1,
                         "Q": 0.1, "H": 0.1, "D": -0.4, "E": -0.4, "K": -0.3, "R": -0.3}))
    rows.append(vec({"A": 1.0, "V": 0.7, "S": 0.5, "C": 0.5, "T": 0.4, "G": 0.4, "I": 0.3,
                     "L": 0.2, "P": -1.0, "D": -0.8, "E": -0.8, "K": -0.8, "R": -0.8,
                     "F": -0.2, "W": -0.3, "Y": -0.3, "N": -0.4, "Q": -0.3, "H": -0.2,
                     "M": 0.0}))
    rows.append(vec({"P": -0.8, "D": -0.3, "E": -0.2, "K": -0.2, "R": -0.1,
                     "H": 0.2, "Q": 0.2, "L": 0.1, "F": 0.1, "Y": 0.1, "W": 0.1,
                     "S": 0.1, "A": 0.1}))
    rows.append(vec({"A": 1.5, "G": 0.9, "S": 0.9, "C": 0.8, "T": 0.4, "Q": -0.3, "P": -2.0},
                    default=-1.0))
    rows.append(vec({"P": -1.5, "Q": 0.2, "A": 0.1, "E": 0.1, "D": 0.1, "S": 0.1}))
    w = np.array(rows)
    # cleavage site c from 14 to 42 -> filter start t = c - 13 from 1 to 29
    return dict(weight=w, bias=-3.5, pool="max", start=1, end=30)


def build(features, classes):
    filters = []
    coefs = []

    # 1. Hydrophobic core, 8-residue window, must lie in the first ~33 residues.
    filters.append(hyd_filter(8, -3.0, 1, 26)); coefs.append(0.6)
    # 2. Longer (12-residue) hydrophobic core, stricter threshold.
    filters.append(hyd_filter(12, -4.5, 1, 22)); coefs.append(0.4)
    # 3. Hydrophobic core starting very early (n-region is short): residues 1..~16.
    #    Separates signal peptides from signal anchors / TM helices with longer
    #    cytoplasmic N-terminal tails.
    filters.append(hyd_filter(8, -2.5, 1, 9)); coefs.append(0.8)

    # 4. Cleavage-site detector preceded by hydrophobic stretch.
    filters.append(cleavage_filter()); coefs.append(0.7)

    # 5. No acidic residues in the first 20 residues (n- and h-region).
    w = np.zeros((20, 20))
    w[1:, IDX["D"]] = -1.0
    w[1:, IDX["E"]] = -1.0
    filters.append(dict(weight=w, bias=3.0, pool="max", start=0, end=1)); coefs.append(0.7)

    # 6. Positive n-region: K/R in residues 1..6, acidic disfavoured.
    w = np.zeros((7, 20))
    w[1:, IDX["K"]] = 1.0
    w[1:, IDX["R"]] = 1.0
    w[1:, IDX["D"]] = -1.0
    w[1:, IDX["E"]] = -1.0
    filters.append(dict(weight=w, bias=1.0, pool="max", start=0, end=1)); coefs.append(0.3)

    # 7. Transmembrane-like helix penalty: a 20-residue window that is hydrophobic
    #    throughout (signal-peptide cores are shorter, flanked by polar n/c regions).
    w = np.tile(vec(HYD), (18, 1))
    filters.append(dict(weight=w, bias=-12.0, pool="max", start=0, end=53)); coefs.append(-0.5)

    # 8. Hydrophobic stretches deep in the window but not near the N-terminus
    #    (internal TM helices / signal anchors with long cytoplasmic tails).
    filters.append(hyd_filter(10, -4.5, 30, 61)); coefs.append(-0.15)

    # 9. Mitochondrial / nuclear style: many charged residues in residues 1..30.
    w = np.zeros((30, 20))
    for a in "DEKR":
        w[1:, IDX[a]] = 0.25
    filters.append(dict(weight=w, bias=-2.0, pool="max", start=0, end=1)); coefs.append(-0.4)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    b = np.array([0.0, -3.0])
    return dict(filters=filters, V=V, b=b)
