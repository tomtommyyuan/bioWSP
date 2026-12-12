import numpy as np

# Column order A, C, G, T
BG = np.array([0.29, 0.21, 0.21, 0.29])  # human genome background composition

# TATA box (TBP site) probability matrix, written from the classic Bucher (1990) / JASPAR TBP
# consensus "S TATAWAWR S", with two G/C-leaning flank positions on each side.
TATA_PROBS = np.array([
    [0.20, 0.30, 0.30, 0.20],  # flank -2
    [0.15, 0.35, 0.30, 0.20],  # flank -1 (often C/G before TATA)
    [0.05, 0.10, 0.03, 0.82],  # T
    [0.90, 0.02, 0.01, 0.07],  # A
    [0.07, 0.02, 0.01, 0.90],  # T
    [0.85, 0.01, 0.02, 0.12],  # A
    [0.62, 0.02, 0.02, 0.34],  # W
    [0.90, 0.01, 0.03, 0.06],  # A
    [0.55, 0.03, 0.07, 0.35],  # W
    [0.40, 0.08, 0.40, 0.12],  # R
    [0.25, 0.30, 0.30, 0.15],  # flank +1
    [0.25, 0.30, 0.30, 0.15],  # flank +2
])

# Initiator (human Inr, BBCA+1BW), positions -2, -1, +1, +2, +3, +4 relative to the TSS.
INR_PROBS = np.array([
    [0.15, 0.35, 0.20, 0.30],  # -2  (Y-leaning)
    [0.08, 0.62, 0.08, 0.22],  # -1  C (strong)
    [0.70, 0.06, 0.16, 0.08],  # +1  A (strong)
    [0.20, 0.30, 0.25, 0.25],  # +2  N
    [0.30, 0.15, 0.15, 0.40],  # +3  W
    [0.15, 0.32, 0.18, 0.35],  # +4  Y
])


def log_odds(probs):
    return np.log2(probs / BG[None, :])


def revcomp(w):
    # reverse positions and complement bases (A<->T, C<->G): column order A,C,G,T -> T,G,C,A
    return w[::-1, ::-1].copy()


def build(features, classes):
    tata = log_odds(TATA_PROBS)        # (12, 4), core starts at row 2
    inr = log_odds(INR_PROBS)          # (6, 4), TSS (+1) at row 2

    filters = []
    weights = []

    # Positive windows: plus-strand promoter -> TSS (+1) at index 49, TATA core first base ~ -31 (index ~18,
    # range about -37..-22 -> 12..27); minus-strand promoter -> TSS at index 10, TATA reads reverse-complemented
    # with its core occupying forward indices ~ (10+u-7)..(10+u), u = 22..37.
    # 1) TATA box, plus strand. Filter start = core start - 2.
    filters.append({"weight": tata, "bias": 0.0, "pool": "max", "start": 8, "end": 28})
    weights.append(1.0)
    # 2) TATA box, minus strand (reverse complement). rc core start = u + 3 in [25, 40]; rc filter
    #    has its 2 "flank +" rows first, so filter start = core start - 2.
    filters.append({"weight": revcomp(tata), "bias": 0.0, "pool": "max", "start": 21, "end": 41})
    weights.append(1.0)

    # 3) Initiator at the TSS, plus strand: row 2 (+1) at index 49 -> filter start 47, allow +-2.
    filters.append({"weight": inr, "bias": 0.0, "pool": "max", "start": 45, "end": 50})
    weights.append(0.5)
    # 4) Initiator, minus strand: rc filter has +4 at row 0 and +1 at row 3; +1 at index 10 -> start 7, +-2.
    filters.append({"weight": revcomp(inr), "bias": 0.0, "pool": "max", "start": 5, "end": 10})
    weights.append(0.5)

    # 5) CpG dinucleotide frequency over the whole window (promoters, even TATA ones, escape CpG depletion).
    cg = np.zeros((2, 4))
    cg[0, 1] = 1.0
    cg[1, 2] = 1.0
    filters.append({"weight": cg, "bias": -1.0, "pool": "mean", "start": 0, "end": 299})
    weights.append(299 * 0.3)  # ~0.3 bits per CpG

    # 6) G+C content over the whole window.
    gc = np.zeros((1, 4))
    gc[0, 1] = 1.0
    gc[0, 2] = 1.0
    filters.append({"weight": gc, "bias": 0.0, "pool": "mean", "start": 0, "end": 300})
    weights.append(8.0)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(weights)
    # Threshold: rough midpoint between expected positive (~18) and negative (~9) totals.
    b = np.array([0.0, -12.0])
    return {"filters": filters, "V": V, "b": b}
