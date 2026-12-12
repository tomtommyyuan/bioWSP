import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# TOP-IDP disorder propensity scale (Campen et al. 2008): positive = disorder-promoting.
TOP_IDP = {
    "W": -0.884, "F": -0.697, "Y": -0.510, "I": -0.486, "M": -0.397, "L": -0.326,
    "V": -0.121, "N": 0.007, "C": 0.020, "T": 0.059, "A": 0.060, "G": 0.166,
    "R": 0.180, "D": 0.192, "H": 0.303, "Q": 0.318, "S": 0.341, "K": 0.586,
    "E": 0.736, "P": 0.987,
}

# Kyte-Doolittle hydropathy.
KD = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8, "G": -0.4,
    "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Parameters set by hand (defaults); build() reads these.
P = dict(
    top_w=(1.0, 2.0, 3.0),      # weights of TOP-IDP means over windows 15, 41, 65
    top_win=(15, 41, 65),
    charge_w=3.0,               # |net charge| per residue over 31 residues
    kd_w=0.15,                  # mean hydropathy (order) over 41 residues
    hyd_cluster_w=0.25,         # hydrophobic clusters (order)
    arom_w=0.3,                 # aromatic / cysteine density (order)
    lc_w=0.25,                  # low-complexity homo-runs of disorder-promoting residues
    term_w=0.10,                # per missing residue near chain termini
    long_w=6.0,                 # TOP-IDP over ~95 residues (31-wide sum, then mean over 65)
    longmax_w=4.0,              # max-pooled 31-wide TOP-IDP average above 0.25
    bias=-13.0,                 # decision threshold (affects only sensitivity/specificity)
)


def vec(scale):
    return np.array([scale[a] for a in AA], dtype=float)


def onehot(letters, val=1.0):
    v = np.zeros(20)
    for a in letters:
        v[AA.index(a)] = val
    return v


def build(features, classes, p=None):
    p = dict(P) if p is None else p
    filters = []
    coefs = []

    def add(weight, bias, pool, window, coef):
        filters.append(dict(weight=np.asarray(weight, float), bias=float(bias),
                            pool=pool, window=int(window)))
        coefs.append(float(coef))

    # 1. TOP-IDP smoothed over several windows. Offset +1 keeps relu linear (min value -0.884).
    top = vec(TOP_IDP)
    for w_, win in zip(p["top_w"], p["top_win"]):
        add((top + 1.0)[None, :], 0.0, "mean", win, w_)

    # 2. Net charge magnitude over 31 residues: relu(pos - neg) + relu(neg - pos).
    ch = onehot("KR") - onehot("DE")
    L = 31
    add(np.tile(ch / L, (L, 1)), 0.0, "mean", 9, p["charge_w"])
    add(np.tile(-ch / L, (L, 1)), 0.0, "mean", 9, p["charge_w"])

    # 3. Mean hydropathy over 41 residues (order-promoting). Offset to keep positive.
    kd = vec(KD)
    add((kd + 4.5)[None, :], 0.0, "mean", 41, -p["kd_w"])

    # 4. Hydrophobic clusters: >=4 of 7 strongly hydrophobic residues; mean-pooled.
    hyd = onehot("ILVFMWY")
    add(np.tile(hyd, (7, 1)), -3.0, "mean", 21, -p["hyd_cluster_w"])

    # 5. Aromatic + cysteine density over 21 residues (folded cores, disulfide domains).
    ar = onehot("WFYC")
    add(np.tile(ar, (21, 1)), 0.0, "mean", 21, -p["arom_w"])

    # 6. Low-complexity runs of disorder-promoting residues (P, S, G, E, Q, K, A, D, R, N).
    for a in "PSGEQKADRN":
        add(np.tile(onehot(a), (9, 1)), -3.0, "mean", 15, p["lc_w"])
    # Mixed low-complexity: PG / SG / PS / proline-rich
    for pair in ("PS", "GS", "PT", "EK", "RS", "PA", "QP"):
        add(np.tile(onehot(pair), (11, 1)), -7.0, "mean", 15, p["lc_w"])

    # 7. Termini: number of window positions falling off the chain, max-pooled.
    W = 31
    add(-np.ones((W, 20)), float(W), "max", 41, p["term_w"])

    # 8. Long-range composition: 31-wide TOP-IDP average, mean-pooled over 65 (~95 residues).
    if p["long_w"]:
        add(np.tile((top + 1.0) / 31.0, (31, 1)), 0.0, "mean", 65, p["long_w"])
    # 9. Max over 65 of the 31-wide TOP-IDP average: is there a strongly disorder-like
    #    stretch anywhere within ~50 residues? Only counts above a threshold (bias).
    if p["longmax_w"]:
        add(np.tile((top + 1.0) / 31.0, (31, 1)), -1.25, "max", 65, p["longmax_w"])

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    b = np.array([0.0, p["bias"]])
    return dict(filters=filters, V=V, b=b)
