"""Hand-written signal-peptide detector (no training).

A classical Sec/SPI signal peptide has three parts (von Heijne):
  n-region : 1-5 residues right after Met, often positively charged (K/R), never acidic
  h-region : 7-15 strongly hydrophobic residues (L, A, V, I, F, ...), no charges, rarely P
  c-region : 3-7 polar/small residues ending in the cleavage site, with the "-3,-1 rule"
             (small neutral residues, mostly A, at -3 and -1; no P at -3..+1).
The whole thing sits within the first ~45 residues, h-region typically starting by residue ~10.

Main confounders among the negatives:
  * signal anchors / transmembrane helices: hydrophobic stretch that is LONGER (>= 18-20)
    and usually preceded by a charged cytosolic tail;
  * mitochondrial transit peptides: amphipathic, rich in R/K interspersed with L/A,
    no continuous apolar stretch.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}


def vec(d, default=0.0):
    v = np.full(20, float(default))
    for k, val in d.items():
        for a in k:
            v[IDX[a]] = val
    return v


# Hydrophobicity tuned for signal-peptide h-regions (roughly Kyte-Doolittle / GES-like,
# with charges strongly penalised: a single charge breaks an h-region).
HYD = vec({
    "L": 1.0, "I": 1.0, "V": 0.9, "F": 0.9, "M": 0.7, "W": 0.6, "A": 0.6, "C": 0.6,
    "G": 0.1, "T": 0.0, "S": -0.1, "Y": 0.0,
    "P": -1.0, "H": -0.8, "N": -1.0, "Q": -1.0,
    "D": -2.0, "E": -2.0, "K": -2.0, "R": -2.0,
})

# residue at -1 of the cleavage site
M1 = vec({"A": 1.6, "G": 1.0, "S": 1.0, "C": 0.9, "T": 0.5, "Q": 0.0,
          "P": -2.0, "D": -1.2, "E": -1.2, "K": -1.2, "R": -1.2, "H": -1.0,
          "F": -1.2, "W": -1.2, "Y": -1.2, "I": -1.0, "L": -1.0, "V": -0.6,
          "M": -0.8, "N": -0.5})
# residue at -3
M3 = vec({"A": 1.0, "V": 0.8, "S": 0.6, "T": 0.6, "C": 0.6, "G": 0.5, "I": 0.4,
          "L": 0.2, "M": 0.0, "Q": -0.2, "N": -0.3,
          "P": -1.2, "D": -1.0, "E": -1.0, "K": -1.0, "R": -1.0, "H": -0.5,
          "F": -0.5, "W": -0.8, "Y": -0.5})
# residue at -2: fairly free, P disfavoured
M2 = vec({"P": -0.8, "D": -0.2, "E": -0.2})
# +1 (first mature residue): no P
P1 = vec({"P": -1.2})
# c-region (-5,-4): polar/small/turn residues fine, charge mildly bad
CREG = vec({"G": 0.3, "S": 0.3, "T": 0.3, "P": 0.3, "A": 0.2, "Q": 0.1, "N": 0.1,
            "D": -0.4, "E": -0.4, "K": -0.4, "R": -0.4})


def const_filter(v, start, end, pool, bias):
    return {"weight": v.reshape(1, 20).copy(), "bias": float(bias), "pool": pool,
            "start": int(start), "end": int(end)}


def build(features, classes):
    filters, V = [], []

    def add(f, v):
        filters.append(f)
        V.append(float(v))

    # 1. h-region core: best 8-residue hydrophobic window starting at residues 1..24
    add({"weight": np.tile(HYD, (8, 1)), "bias": -3.6, "pool": "max", "start": 1, "end": 25}, 1.0)

    # 2. longer h-region: best 12-residue window starting at residues 1..22
    add({"weight": np.tile(HYD, (12, 1)), "bias": -4.8, "pool": "max", "start": 1, "end": 23}, 0.6)

    # 3. early h-region (starting by residue ~10), the typical position in SPs
    add({"weight": np.tile(HYD, (7, 1)), "bias": -3.2, "pool": "max", "start": 2, "end": 12}, 0.6)

    # 4. average hydrophobicity of residues 1..28 (kept linear by a large positive bias)
    add(const_filter(HYD + 2.5, 1, 29, "mean", 0.0), 2.0)

    # 5. acidic residues in residues 1..22 (n- and h-regions are almost never acidic)
    add(const_filter(vec({"D": 1.0, "E": 1.0}), 1, 23, "mean", 0.0), -6.0)

    # 6. positive n-region: K/R in residues 1..5
    add(const_filter(vec({"K": 1.0, "R": 1.0}), 1, 6, "mean", 0.0), 0.8)

    # 7. h-region end + c-region + cleavage site, width 13:
    #    offsets 0..6 hydrophobic, 7..8 c-region, 9 = -3, 10 = -2, 11 = -1, 12 = +1
    w = np.zeros((13, 20))
    for j in range(7):
        w[j] = 0.5 * HYD
    w[7] = CREG
    w[8] = CREG
    w[9] = M3
    w[10] = M2
    w[11] = M1
    w[12] = P1
    # cleavage after residue t+11; SPs of 14..46 residues -> t+12 in 14..46 -> t in 2..34
    add({"weight": w, "bias": -3.0, "pool": "max", "start": 2, "end": 35}, 0.6)

    # 8. transmembrane-length hydrophobic stretch (>= ~20, too long for an h-region):
    #    signal anchors and TM helices of non-secreted membrane proteins. Only windows starting
    #    at residue >= 8, so that a long h-region of a genuine SP right after Met is not penalised.
    add({"weight": np.tile(HYD, (20, 1)), "bias": -10.0, "pool": "max", "start": 8, "end": 51}, -0.6)

    # 9. mitochondrial-like N-terminus: many R in residues 1..20
    add(const_filter(vec({"R": 1.0}), 1, 21, "mean", 0.0), -2.0)

    V = np.array(V)
    Vm = np.zeros((2, len(filters)))
    Vm[1] = V
    # threshold: cytosolic proteins score ~0-2, signal anchors ~5, SPs ~8-11 before this offset
    b = np.array([0.0, -9.0])
    return {"filters": filters, "V": Vm, "b": b}
