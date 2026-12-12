import numpy as np

# ---------------------------------------------------------------------------
# Hand-written CTCF occupancy model (no training).
#
# score = W_MOTIF * m + D + GATE_GAMMA * [relu(m - M0 + g) - relu(g)] + const
#   m = CTCF motif log-odds (bits) of the 20 bp match
#   D = linear DNase-seq accessibility score (local signal + peak, minus
#       broad 1 kb signal and distance to the nearest DNase peak)
#   g = GATE_K * (D - GATE_D0): the two ReLU units make the motif weight
#       ~W_MOTIF at closed sites and ~W_MOTIF + GATE_GAMMA at open sites.
#
# The motif is written in the "CCAsyAGrkGGCrs" orientation of the CTCF core
# (Kim et al. 2007 / JASPAR MA0139 / HOMER CTCF), with its weak 5' "TGG" and
# 3' "TR" flanks.  Core position 1 sits at offset -7, so the 20 bp model
# spans offsets -10..9 (the match).  Dev evaluations confirmed this
# orientation and alignment.
# ---------------------------------------------------------------------------

BASES = "ACGT"

# Probabilities (A, C, G, T) for offsets -10 .. 9
PWM = np.array([
    [0.18, 0.22, 0.20, 0.40],  # -10 T
    [0.18, 0.18, 0.46, 0.18],  # -9  G
    [0.15, 0.20, 0.50, 0.15],  # -8  G
    [0.10, 0.70, 0.10, 0.10],  # -7  C   core 1
    [0.12, 0.58, 0.18, 0.12],  # -6  C
    [0.70, 0.06, 0.18, 0.06],  # -5  A
    [0.06, 0.55, 0.33, 0.06],  # -4  S
    [0.08, 0.52, 0.10, 0.30],  # -3  Y
    [0.80, 0.05, 0.10, 0.05],  # -2  A
    [0.02, 0.02, 0.94, 0.02],  # -1  G
    [0.35, 0.03, 0.58, 0.04],  #  0  R
    [0.05, 0.08, 0.52, 0.35],  #  1  K
    [0.02, 0.02, 0.94, 0.02],  #  2  G
    [0.03, 0.02, 0.92, 0.03],  #  3  G
    [0.05, 0.84, 0.06, 0.05],  #  4  C
    [0.35, 0.06, 0.53, 0.06],  #  5  R
    [0.06, 0.46, 0.38, 0.10],  #  6  S   core 14
    [0.18, 0.22, 0.20, 0.40],  #  7  T
    [0.32, 0.18, 0.32, 0.18],  #  8  R
    [0.22, 0.26, 0.26, 0.26],  #  9  n
])
PWM_START = -10

GATE_GAMMA = 0.65 # extra logit per bit where the site is accessible
GATE_M0 = 12.0      # bits: centre of the motif scores of candidate sites
GATE_K = 5.0        # sharpness of the accessibility gate
GATE_D0 = 0.5      # accessibility score where the gate opens
W_MOTIF = 0.08  # logit per bit of motif log-odds
BIAS = -6.0

DNASE = {
    "dnase_100bp": 1.5,
    "dnase_motif": 0.7,
    "dnase_1kb": -0.3,
    "dnase_peak": 1.5,
    "dnase_peak_distance": -0.3,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nF = len(features)
    ci = {c: i for i, c in enumerate(classes)}
    pos, neg = ci["occupied"], ci["not_occupied"]

    lin = np.zeros(nF)
    llr = np.log2(PWM / PWM.sum(1, keepdims=True) / 0.25)
    for j in range(llr.shape[0]):
        k = PWM_START + j
        for bi, B in enumerate(BASES):
            lin[idx[f"pos_{k}_{B}"]] += W_MOTIF * llr[j, bi]
    for f, w in DNASE.items():
        lin[idx[f]] += w

    W0 = np.zeros((2, nF))
    W0[pos], W0[neg] = lin / 2, -lin / 2
    b = np.array([0.0, 0.0])
    b[pos], b[neg] = BIAS / 2, -BIAS / 2
    out = {"W0": W0, "b": b}

    if GATE_GAMMA:
        # Accessibility-gated extra motif weight:
        #   GAMMA * [relu(m - M0 + g) - relu(g)],  g = K * (D - D0)
        # = GAMMA * (m - M0) where accessibility D is high, 0 where it is low.
        m_vec = np.zeros(nF)
        for j in range(llr.shape[0]):
            k = PWM_START + j
            for bi, B in enumerate(BASES):
                m_vec[idx[f"pos_{k}_{B}"]] = llr[j, bi]
        d_vec = np.zeros(nF)
        for f, w in DNASE.items():
            d_vec[idx[f]] = w
        W1 = np.stack([m_vec + GATE_K * d_vec, GATE_K * d_vec])
        b1 = np.array([-GATE_M0 - GATE_K * GATE_D0, -GATE_K * GATE_D0])
        W2 = np.zeros((2, 2))
        W2[pos] = [GATE_GAMMA / 2, -GATE_GAMMA / 2]
        W2[neg] = [-GATE_GAMMA / 2, GATE_GAMMA / 2]
        out.update(W1=W1, b1=b1, W2=W2)
    return out
