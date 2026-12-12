import numpy as np

# Column order: A, C, G, T
BG = np.array([0.30, 0.20, 0.20, 0.30])  # human genomic background

# Approximate human 3' splice site (acceptor) base frequencies, from the literature
# (Shapiro & Senapathy-style consensus: branch-region ... (Y)n N C A G | G).
# Positions are relative to the intron/exon boundary: -1 is the G of the AG, +1 the first exon base.
def _acceptor_freqs():
    rows = []
    # -22 .. -15: start of the polypyrimidine tract, moderately pyrimidine rich
    for _ in range(8):
        rows.append([0.17, 0.28, 0.13, 0.42])
    # -14 .. -5: core polypyrimidine tract, strongly C/T rich, AG-exclusion zone (A, G depleted)
    for _ in range(10):
        rows.append([0.09, 0.33, 0.10, 0.48])
    rows.append([0.24, 0.31, 0.21, 0.24])   # -4  N (slight C)
    rows.append([0.07, 0.62, 0.01, 0.30])   # -3  Y (CAG > TAG >> AAG)
    rows.append([0.994, 0.002, 0.002, 0.002])  # -2  A
    rows.append([0.002, 0.002, 0.994, 0.002])  # -1  G
    rows.append([0.25, 0.14, 0.49, 0.12])   # +1  G preferred
    rows.append([0.27, 0.22, 0.20, 0.31])   # +2  ~N
    rows.append([0.24, 0.26, 0.24, 0.26])   # +3  ~N (exon composition, slightly GC)
    rows.append([0.24, 0.26, 0.24, 0.26])   # +4
    f = np.array(rows, dtype=float)
    return f / f.sum(axis=1, keepdims=True)


G_INDEX = 21  # row of the -1 G in the matrix above (rows 0..21 are -22..-1)


def _pwm():
    return np.log2(_acceptor_freqs() / BG)


def _revcomp(w):
    # reverse positions and complement bases (A<->T, C<->G == reverse the ACGT column order)
    return w[::-1, ::-1].copy()


def build(features, classes):
    L = 600
    pwm = _pwm()
    w = pwm.shape[0]
    rc = _revcomp(pwm)

    # The boundary sits near the window centre (~300). Allow some slack about the exact
    # convention: the G of AG (plus strand) at index 293..306.
    lo, hi = 293, 306
    plus_start, plus_end = lo - G_INDEX, hi - G_INDEX + 1
    # on the reverse-complemented motif the G becomes a C at row w-1-G_INDEX
    gr = w - 1 - G_INDEX
    minus_start, minus_end = lo - gr, hi - gr + 1

    T = 4.0  # bits; random genomic positions rarely exceed this, true acceptors are ~12-20
    filters = [
        # thresholded motif hits (sum of the two ~= max over strands)
        {"weight": pwm, "bias": -T, "pool": "max", "start": plus_start, "end": plus_end},
        {"weight": rc, "bias": -T, "pool": "max", "start": minus_start, "end": minus_end},
        # linear (unthresholded) best motif score, small weight: tie-breaker among low scorers
        {"weight": pwm, "bias": 60.0, "pool": "max", "start": plus_start, "end": plus_end},
        {"weight": rc, "bias": 60.0, "pool": "max", "start": minus_start, "end": minus_end},
    ]
    # GC content around the centre: windows containing an exon are GC-richer than intronic /
    # intergenic background. Strand-symmetric region (exon is right of centre on +, left on -).
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    filters.append({"weight": gc, "bias": 0.0, "pool": "mean", "start": 150, "end": 450})

    score_w = np.array([1.0, 1.0, 0.08, 0.08, 6.0])
    # constant so that score ~ 0 between typical negatives and positives
    offset = -(0.08 * 2 * 60.0) - 6.0 * 0.42 - 0.08 * 2 * 2.0 - 3.0
    K = len(filters)
    V = np.zeros((2, K))
    V[1] = score_w / 2
    V[0] = -score_w / 2
    b = np.array([-offset / 2, offset / 2])
    for fl in filters:
        assert 0 <= fl["start"] < fl["end"] <= L + 1 - fl["weight"].shape[0]
    return {"filters": filters, "V": V, "b": b}
