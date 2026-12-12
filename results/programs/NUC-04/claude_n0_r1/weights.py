import numpy as np

# Column order A, C, G, T
BG = np.array([0.30, 0.20, 0.20, 0.30])  # human genome background composition

# TATA box (TBP site) probability matrix, written from the Bucher / EPD / JASPAR TBP consensus
# S T A T A W A W R S S  (row 1 is the first T of the core TATAWAWR)
TATA_PROBS = np.array([
    # A     C     G     T
    [0.20, 0.32, 0.33, 0.15],  # -1 flank, slight G/C preference
    [0.04, 0.05, 0.02, 0.89],  # T
    [0.90, 0.02, 0.02, 0.06],  # A
    [0.08, 0.02, 0.02, 0.88],  # T
    [0.86, 0.01, 0.02, 0.11],  # A
    [0.60, 0.02, 0.03, 0.35],  # W
    [0.84, 0.02, 0.05, 0.09],  # A
    [0.55, 0.05, 0.10, 0.30],  # W
    [0.42, 0.10, 0.38, 0.10],  # R
    [0.22, 0.30, 0.33, 0.15],  # flank, G/C
    [0.22, 0.30, 0.33, 0.15],  # flank, G/C
])

# Initiator (Inr) YYANWYY, A = TSS (+1) at row 2
INR_PROBS = np.array([
    [0.08, 0.45, 0.07, 0.40],  # Y
    [0.05, 0.55, 0.05, 0.35],  # Y
    [0.80, 0.05, 0.10, 0.05],  # A (+1)
    [0.25, 0.25, 0.25, 0.25],  # N
    [0.40, 0.08, 0.07, 0.45],  # W
    [0.10, 0.40, 0.10, 0.40],  # Y
    [0.10, 0.40, 0.10, 0.40],  # Y
])


def log_odds(probs, floor=-3.0):
    lo = np.log2(probs / BG[None, :])
    return np.maximum(lo, floor)


def revcomp(w):
    # reverse positions, complement bases (A<->T, C<->G == reverse the column order ACGT -> TGCA)
    return w[::-1, ::-1].copy()


def build(features, classes):
    L = 300
    tata = log_odds(TATA_PROBS)
    tata_max = tata.max(axis=1).sum()
    tata_bias = -0.5 * tata_max         # only reasonably good TATA matches fire

    inr = log_odds(INR_PROBS)
    inr_max = inr.max(axis=1).sum()
    inr_bias = -0.6 * inr_max

    filters = []
    # Plus-strand promoter: TSS at index 49, core T of TATA at -36..-23 -> index 13..26, filter start = index-1
    filters.append({"weight": tata, "bias": float(tata_bias), "pool": "max", "start": 12, "end": 26})
    # Minus-strand promoter: TSS at index 10, upstream -u lies at index 10+u; RC filter has core T at row 9
    # u = 23..36 -> index 33..46 -> start 24..37
    filters.append({"weight": revcomp(tata), "bias": float(tata_bias), "pool": "max", "start": 24, "end": 38})
    # GC fraction of the window
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    filters.append({"weight": gc, "bias": 0.0, "pool": "mean", "start": 0, "end": L})
    # CpG dinucleotide frequency
    cg = np.zeros((2, 4)); cg[0, 1] = 1.0; cg[1, 2] = 1.0
    filters.append({"weight": cg, "bias": -1.0, "pool": "mean", "start": 0, "end": L - 1})
    # Inr at the TSS, plus strand: A(+1) at index 49 -> start 47 (+-3)
    filters.append({"weight": inr, "bias": float(inr_bias), "pool": "max", "start": 44, "end": 51})
    # Inr, minus strand: RC filter, A(+1) maps to row 4 -> start = 10-4 = 6 (+-3)
    filters.append({"weight": revcomp(inr), "bias": float(inr_bias), "pool": "max", "start": 3, "end": 10})

    # Linear read-out on promoter-vs-background score
    w_tata = 1.0      # per bit above threshold
    w_gc = 30.0       # 0.10 GC difference -> 3 units
    w_cpg = 60.0      # 0.03 CpG frequency difference -> 1.8 units
    w_inr = 0.3
    v = np.array([w_tata, w_tata, w_gc, w_cpg, w_inr, w_inr])
    # intercept: midpoint between typical background (GC~0.41, CpG~0.01, no TATA) and
    # a TATA promoter (GC~0.50, CpG~0.03, TATA ~4 bits above threshold)
    bg_score = w_gc * 0.41 + w_cpg * 0.01 + 0.3
    pr_score = w_gc * 0.50 + w_cpg * 0.03 + 4.0
    b1 = -0.5 * (bg_score + pr_score)

    V = np.zeros((2, len(filters)))
    V[1] = 0.5 * v
    V[0] = -0.5 * v
    b = np.array([-0.5 * b1, 0.5 * b1])
    return {"filters": filters, "V": V, "b": b}
