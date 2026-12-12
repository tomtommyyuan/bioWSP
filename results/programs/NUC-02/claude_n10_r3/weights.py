import numpy as np

# Column order A, C, G, T
BG = np.array([0.29, 0.21, 0.21, 0.29])  # human genomic background

UP = 29    # intron positions covered: -UP ... -1  (-2,-1 = the AG)
DOWN = 3   # exon positions covered: +1 ... +DOWN


def _acceptor_freqs():
    """Approximate human splice acceptor base frequencies on the gene strand (A, C, G, T),
    positions -UP .. -1 (intron) then +1 .. +DOWN (exon)."""
    rows = []
    for pos in range(-UP, 0):
        if pos <= -21:
            f = [0.20, 0.27, 0.20, 0.33]      # distal polypyrimidine tract / branch region
        elif pos <= -15:
            f = [0.15, 0.30, 0.15, 0.40]
        elif pos <= -5:
            f = [0.09, 0.35, 0.11, 0.45]      # core polypyrimidine tract
        elif pos == -4:
            f = [0.22, 0.33, 0.20, 0.25]
        elif pos == -3:
            f = [0.06, 0.66, 0.01, 0.27]      # yAG: C >> T
        elif pos == -2:
            f = [1.0, 0.0, 0.0, 0.0]          # A of AG (invariant)
        else:
            f = [0.0, 0.0, 1.0, 0.0]          # G of AG (invariant)
        rows.append(f)
    exon = [
        [0.25, 0.13, 0.50, 0.12],  # +1: G preferred
        [0.25, 0.22, 0.23, 0.30],  # +2
        [0.24, 0.26, 0.26, 0.24],  # +3
    ]
    rows += exon[:DOWN]
    return np.array(rows, dtype=float)


EXON_POS = 300         # window index of the first exon base for plus-strand genes
MINUS_EXON_POS = 300   # forward index of the first exon base for minus-strand genes
FLOOR = -4.0           # floor on log-odds for ordinary positions
AG_MISMATCH = -20.0   # penalty for a non-A at -2 or non-G at -1
AG_MATCH = None        # (log-odds of the invariant base, computed)
RELU_BIAS = 15.0       # keeps weak but AG-containing sites above zero
THRESH = 15.0          # decision threshold on the summed score (PWM > ~0 bits)
GC_WEIGHT = 0.0        # GC-content feature (tried on dev at 12: slightly worse, disabled)
GC_START, GC_END = 200, 400
AGEZ_WEIGHT = 1.0      # penalty (bits) per extra AG in the AG-exclusion zone, -30 .. -4 (2.0: not better)
AGEZ_FROM, AGEZ_TO = -30, -4


def _pwm():
    F = _acceptor_freqs()
    W = np.zeros_like(F)
    for i, f in enumerate(F):
        pos = i - UP if i < UP else i - UP + 1
        if pos in (-2, -1):
            W[i] = np.where(f > 0.5, np.log2(1.0 / BG), AG_MISMATCH)
        else:
            f = f / f.sum()
            W[i] = np.maximum(np.log2(np.maximum(f, 1e-6) / BG), FLOOR)
    return W


def _rc(w):
    return w[::-1, ::-1].copy()


def build(features, classes):
    W = _pwm()
    w = W.shape[0]
    Wrc = _rc(W)
    # plus strand: first exon base (filter row UP) at EXON_POS
    t_plus = EXON_POS - UP
    # minus strand: reverse complement; first exon base is row (w-1-UP) of the rc filter
    t_minus = MINUS_EXON_POS - (w - 1 - UP)
    filters = [
        {"weight": W, "bias": RELU_BIAS, "pool": "max", "start": t_plus, "end": t_plus + 1},
        {"weight": Wrc, "bias": RELU_BIAS, "pool": "max", "start": t_minus, "end": t_minus + 1},
    ]
    v = [1.0, 1.0]
    if GC_WEIGHT:
        # GC fraction around the site: acceptors lie in genes and next to an exon, which are
        # GC-richer than the average genomic position.
        filters.append({"weight": np.array([[0.0, 1.0, 1.0, 0.0]]), "bias": 0.0, "pool": "mean",
                        "start": GC_START, "end": GC_END})
        v.append(GC_WEIGHT)
    if AGEZ_WEIGHT:
        # Count AG dinucleotides between the branch point and the acceptor AG (the "AG exclusion
        # zone"): the spliceosome uses the first AG after the branch point, so real acceptors rarely
        # have one there. Gene-strand AG starting at gene position q (q = AGEZ_FROM .. AGEZ_TO-1).
        ag = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])          # AG, fires 1 exactly on AG
        ct = _rc(ag)                                               # CT on forward strand
        n = AGEZ_TO - AGEZ_FROM
        s_plus = EXON_POS + AGEZ_FROM
        s_minus = MINUS_EXON_POS - 1 - (AGEZ_TO - 1)
        filters.append({"weight": ag, "bias": -1.0, "pool": "mean", "start": s_plus, "end": s_plus + n})
        filters.append({"weight": ct, "bias": -1.0, "pool": "mean", "start": s_minus, "end": s_minus + n})
        v += [-AGEZ_WEIGHT * n, -AGEZ_WEIGHT * n]
    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = v
    # expected background contributions of the context features are folded into the threshold
    b = np.array([THRESH + GC_WEIGHT * 0.41 - AGEZ_WEIGHT * 1.0, 0.0])
    return {"filters": filters, "V": V, "b": b}
