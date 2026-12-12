import numpy as np

# ---------------------------------------------------------------------------
# Hand-written CTCF occupancy model (no fitting).
#
# Sequence part: a CTCF position weight matrix written from memory of the
# canonical CTCF core motif (JASPAR MA0139-like 19-mer
# 5'-TGGCCACCAGGGGGCGCTA-3', i.e. CCAsyAGrkGGCrsy of Kim et al. 2007).
# Because the orientation and exact alignment of the HOCOMOCO v12 20-mer
# relative to this 19-mer are not known exactly, the PWM is evaluated in both
# orientations and at several shifts, each as a hidden unit relu(score - T).
# At a real motif match only the correctly aligned copy clears T, so the sum
# of the units acts as a soft "max" = motif strength of the site.
#
# Accessibility part: linear terms on DNase-seq features (dominant signal).
# ---------------------------------------------------------------------------

BASES = "ACGT"

# probabilities (A, C, G, T) per position of the 19-mer, forward orientation
_CONS = [
    # A     C     G     T
    (0.10, 0.32, 0.13, 0.45),  # 1  T/C
    (0.18, 0.25, 0.42, 0.15),  # 2  G
    (0.30, 0.10, 0.50, 0.10),  # 3  G/A
    (0.05, 0.82, 0.08, 0.05),  # 4  C
    (0.08, 0.84, 0.04, 0.04),  # 5  C
    (0.70, 0.04, 0.22, 0.04),  # 6  A/g
    (0.06, 0.50, 0.40, 0.04),  # 7  s
    (0.03, 0.55, 0.03, 0.39),  # 8  y
    (0.87, 0.02, 0.09, 0.02),  # 9  A
    (0.02, 0.01, 0.96, 0.01),  # 10 G
    (0.40, 0.02, 0.56, 0.02),  # 11 r
    (0.03, 0.02, 0.56, 0.39),  # 12 k
    (0.02, 0.01, 0.96, 0.01),  # 13 G
    (0.03, 0.02, 0.92, 0.03),  # 14 G
    (0.04, 0.88, 0.04, 0.04),  # 15 C
    (0.35, 0.02, 0.60, 0.03),  # 16 r
    (0.06, 0.52, 0.36, 0.06),  # 17 s
    (0.12, 0.35, 0.08, 0.45),  # 18 y/T
    (0.40, 0.18, 0.27, 0.15),  # 19 A
]
CENTER = 9          # 0-based index of the 19-mer column placed at offset 0
SHIFTS = range(-3, 4)
T_BITS = 6.0       # hidden-unit threshold (bits)
W_MOTIF = 0.25    # logit per bit of motif score above threshold
W_MOTIF_GATED = 0.0   # extra logit per bit at accessible sites
GATE = {"dnase_peak": 5.0, "dnase_motif": 2.0}
GATE_OFF = 5.0
LIN = {
    "dnase_motif": 3.0,
    "dnase_100bp": 0.6,
    "dnase_1kb": -1.6,
    "dnase_peak": 4.5,
    "dnase_peak_distance": -1.2,
}
BG = np.array([0.295, 0.205, 0.205, 0.295])


def _logodds():
    p = np.array(_CONS, dtype=float)
    p = (p + 0.01) / (p + 0.01).sum(1, keepdims=True)
    return np.log2(p / BG)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nF = len(features)
    lo = _logodds()                      # (19, 4) forward
    lo_rc = lo[::-1, ::-1]               # reverse complement (A<->T, C<->G)
    L = lo.shape[0]

    units = []
    for mat in (lo, lo_rc):
        centre = CENTER if mat is lo else L - 1 - CENTER
        for s in SHIFTS:
            w = np.zeros(nF)
            ok = True
            for j in range(L):
                off = j - centre + s
                if off < -50 or off > 50:
                    ok = False
                    break
                for bi, B in enumerate(BASES):
                    w[idx[f"pos_{off}_{B}"]] = mat[j, bi]
            if ok:
                units.append(w)
    n = len(units)
    # set 1: motif strength everywhere; set 2: motif strength gated by
    # accessibility (the argument is pushed down by GATE_OFF at closed sites).
    W1a = np.stack(units)
    W1b = W1a.copy()
    for f, v in GATE.items():
        W1b[:, idx[f]] = v
    W1 = np.vstack([W1a, W1b])
    b1 = np.concatenate([np.full(n, -T_BITS), np.full(n, -T_BITS - GATE_OFF)])
    W2 = np.zeros((2, 2 * n))
    W2[1, :n] = W_MOTIF
    W2[1, n:] = W_MOTIF_GATED

    W0 = np.zeros((2, nF))
    b = np.zeros(2)
    for f, v in LIN.items():
        W0[1, idx[f]] = v
    b[1] = -1.0
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
