import numpy as np

# Hand-written model of CTCF occupancy at CTCF motif matches in PC-3 cells.
# Nothing here is fitted; all numbers are prior knowledge.

BASES = "ACGT"

# Approximate CTCF core motif (19 bp, JASPAR MA0139-like orientation,
# consensus T G G C C A C C A G G G G G C G C T A ~ "CCAsyAGrkGGCr"),
# rows = positions, columns = A, C, G, T probabilities.
CTCF_PFM = np.array([
    [0.20, 0.30, 0.20, 0.30],  # 1  t (weak)
    [0.20, 0.15, 0.45, 0.20],  # 2  g (weak)
    [0.10, 0.35, 0.45, 0.10],  # 3  s
    [0.05, 0.85, 0.05, 0.05],  # 4  C
    [0.05, 0.80, 0.10, 0.05],  # 5  C
    [0.55, 0.05, 0.35, 0.05],  # 6  A/g
    [0.05, 0.55, 0.35, 0.05],  # 7  S
    [0.05, 0.55, 0.05, 0.35],  # 8  Y
    [0.90, 0.02, 0.05, 0.03],  # 9  A
    [0.02, 0.02, 0.94, 0.02],  # 10 G
    [0.35, 0.03, 0.60, 0.02],  # 11 R
    [0.03, 0.02, 0.60, 0.35],  # 12 K
    [0.02, 0.01, 0.95, 0.02],  # 13 G
    [0.05, 0.03, 0.87, 0.05],  # 14 G
    [0.05, 0.85, 0.05, 0.05],  # 15 C
    [0.35, 0.05, 0.55, 0.05],  # 16 R
    [0.05, 0.50, 0.35, 0.10],  # 17 S
    [0.20, 0.30, 0.20, 0.30],  # 18 y (weak)
    [0.35, 0.20, 0.30, 0.15],  # 19 r (weak)
])
BACKGROUND = np.array([0.295, 0.205, 0.205, 0.295])

# Placements of the 19-bp core inside the window: both orientations (the
# orientation of the HOCOMOCO model relative to this matrix is not assumed)
# and a few start offsets around the 20-bp match (offsets -10..9).
STARTS = (-11, -10, -9, -8)

# Hidden unit i = relu(S_i - T), S_i = log-odds (nats) at placement i.
# Only the placement that truly matches the site passes T, so the sum of
# units is ~ (motif strength at the real site - T).
THRESH_FRAC = 0.35    # T as a fraction of the maximal log-odds score
W_MOTIF = 0.25         # logit per nat of motif log-odds above T

# Chromatin accessibility (DNase-seq, PC-3): the dominant signal.
W_DNASE = {
    "dnase_peak": 2.0,
    "dnase_motif": 1.2,
    "dnase_100bp": 0.6,
    "dnase_1kb": 0.3,
    "dnase_peak_distance": -0.5,
}
BIAS = -1.5


def _log_odds():
    pfm = CTCF_PFM / CTCF_PFM.sum(axis=1, keepdims=True)
    return np.log(pfm / BACKGROUND)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    c_occ = classes.index("occupied")

    lo = _log_odds()                      # (19, 4) A C G T
    lo_rc = lo[::-1, ::-1]                # reverse complement matrix
    L = lo.shape[0]
    max_score = lo.max(axis=1).sum()
    T = THRESH_FRAC * max_score

    rows = []
    for mat in (lo, lo_rc):
        for s in STARTS:
            w = np.zeros(n)
            for p in range(L):
                k = s + p
                for j, b in enumerate(BASES):
                    w[idx[f"pos_{k}_{b}"]] = mat[p, j]
            rows.append(w)
    W1 = np.array(rows)
    H = W1.shape[0]
    b1 = np.full(H, -T)
    W2 = np.zeros((2, H))
    W2[c_occ, :] = W_MOTIF

    W0 = np.zeros((2, n))
    for f, v in W_DNASE.items():
        W0[c_occ, idx[f]] = v
    b = np.zeros(2)
    b[c_occ] = BIAS

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
