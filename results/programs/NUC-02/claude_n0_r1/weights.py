import numpy as np

# Column order: A, C, G, T
BG = np.array([0.29, 0.21, 0.21, 0.29])  # human genomic background composition


def _acceptor_freqs():
    """Approximate human 3' splice site (acceptor) position frequency matrix, from the
    well-known consensus  (Y)n N C A G | G  : positions -28..-1 (intron) and +1..+3 (exon).
    Returns (31, 4) array; row 26 is the invariant A, row 27 the invariant G."""
    rows = []
    # -28 .. -21 : branch-point / start of polypyrimidine tract, mildly pyrimidine rich
    rows += [[0.18, 0.27, 0.15, 0.40]] * 8
    # -20 .. -15 : polypyrimidine tract
    rows += [[0.12, 0.30, 0.13, 0.45]] * 6
    # -14 .. -5 : core of the polypyrimidine tract (AG exclusion zone)
    rows += [[0.09, 0.33, 0.10, 0.48]] * 10
    # -4 : nearly degenerate, slight pyrimidine bias
    rows += [[0.22, 0.30, 0.18, 0.30]]
    # -3 : C >> T >> A > G   (CAG ~ 2/3, TAG ~ 1/4)
    rows += [[0.06, 0.66, 0.02, 0.26]]
    # -2 : A (invariant), -1 : G (invariant)
    rows += [[0.997, 0.001, 0.001, 0.001]]
    rows += [[0.001, 0.001, 0.997, 0.001]]
    # +1 : G preferred
    rows += [[0.25, 0.14, 0.50, 0.11]]
    # +2, +3 : weak
    rows += [[0.24, 0.20, 0.20, 0.36]]
    rows += [[0.27, 0.23, 0.27, 0.23]]
    f = np.array(rows, dtype=float)
    return f / f.sum(1, keepdims=True)


def _pwm():
    lo = np.log2(_acceptor_freqs() / BG)
    return np.clip(lo, -6.0, None)


AG_ROW = 26        # row of the invariant A in the plus-strand filter
CT_ROW = 30 - 27   # row of the C (complement of G) in the reverse-complement filter


def build(features, classes):
    W = _pwm()                      # plus strand, width 31
    Wrc = W[::-1, ::-1].copy()      # reverse complement (A<->T, C<->G = column reversal)
    w = W.shape[0]
    L = 600

    def window(row, lo, hi):
        # filter start positions t so that the anchor dinucleotide's first base is in [lo, hi]
        s, e = lo - row, hi - row + 1
        s = max(s, 0)
        e = min(e, L - w + 1)
        return s, e

    bias = 0.0  # relu threshold at log-odds 0 (site as likely acceptor as background)
    filters = []
    # tight windows: dinucleotide first base within 296..303 (boundary at the centre)
    # wide windows: 285..315 (tolerates an offset in the centring convention)
    specs = [
        (W, AG_ROW, 296, 303),
        (Wrc, CT_ROW, 296, 303),
        (W, AG_ROW, 285, 315),
        (Wrc, CT_ROW, 285, 315),
    ]
    for F, row, lo, hi in specs:
        s, e = window(row, lo, hi)
        filters.append({"weight": F, "bias": bias, "pool": "max", "start": int(s), "end": int(e)})

    v = np.array([1.0, 1.0, 0.5, 0.5])
    # score threshold: a decent acceptor scores ~10+ bits; random sequence best hit ~3-6 bits
    thr = 8.0
    i_pos = classes.index("acceptor")
    i_neg = 1 - i_pos
    V = np.zeros((2, len(filters)))
    V[i_pos] = v
    b = np.zeros(2)
    b[i_pos] = -thr
    return {"filters": filters, "V": V, "b": b}
