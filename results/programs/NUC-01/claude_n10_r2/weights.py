import numpy as np

# Column order A, C, G, T.
BG = np.array([0.29, 0.21, 0.21, 0.29])  # approximate human genomic background

# Human 5' splice site (donor) position frequency matrix, from the literature
# (Shapiro & Senapathy 1987; Burge 1999 compilations). Positions relative to the
# exon|intron boundary: exon -7..-1, intron +1..+8.
DONOR_PFM = [
    # A     C     G     T
    [0.27, 0.27, 0.25, 0.21],  # -7
    [0.28, 0.27, 0.24, 0.21],  # -6
    [0.27, 0.33, 0.21, 0.19],  # -5
    [0.30, 0.34, 0.20, 0.16],  # -4  (weak C/A)
    [0.33, 0.36, 0.18, 0.13],  # -3  M
    [0.62, 0.11, 0.12, 0.15],  # -2  A
    [0.09, 0.03, 0.80, 0.08],  # -1  G
    [0.002, 0.002, 0.994, 0.002],  # +1 G
    [0.003, 0.012, 0.002, 0.983],  # +2 T (GC donors ~1%)
    [0.60, 0.03, 0.35, 0.02],  # +3  R
    [0.70, 0.08, 0.11, 0.11],  # +4  A
    [0.07, 0.05, 0.80, 0.08],  # +5  G
    [0.16, 0.16, 0.20, 0.48],  # +6  T
    [0.24, 0.20, 0.24, 0.32],  # +7
    [0.23, 0.20, 0.27, 0.30],  # +8
]
EXON_LEN = 7  # index of +1 within the matrix


def donor_pwm():
    p = np.array(DONOR_PFM, dtype=float)
    p = p / p.sum(1, keepdims=True)
    return np.log2(p / BG)


def revcomp(w):
    # reverse the positions and swap A<->T, C<->G
    return w[::-1, ::-1].copy()


# assumed window index of the first intron base (+1) in a positive window
CENTER_FWD = 301   # plus-strand genes
CENTER_RC = 299    # minus-strand genes (forward-strand index of the +1 base)
SLACK = 0
THRESH = -1.0
TIE_WEIGHT = 0.01


def build(features, classes):
    pwm = donor_pwm()
    w = pwm.shape[0]
    filters = []
    vw = []

    # forward-strand donor: +1 at index t + EXON_LEN
    t0 = CENTER_FWD - EXON_LEN
    # minus-strand donor seen reverse-complemented: +1 base is at index
    # t + (w - 1 - EXON_LEN)
    rc = revcomp(pwm)
    t1 = CENTER_RC - (w - 1 - EXON_LEN)

    for W, t in ((pwm, t0), (rc, t1)):
        # thresholded score: ~0 unless a real donor-like motif is present,
        # so the wrong strand contributes little
        filters.append({"weight": W, "bias": -THRESH, "pool": "max",
                        "start": t - SLACK, "end": t + SLACK + 1})
        vw.append(1.0)
        # unthresholded (always positive) copy with a small weight: breaks
        # ties among windows below threshold
        filters.append({"weight": W, "bias": 40.0, "pool": "max",
                        "start": t - SLACK, "end": t + SLACK + 1})
        vw.append(TIE_WEIGHT)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = vw
    b = np.zeros(2)
    # decision point: donor-motif log-odds of about +4 bits on one strand
    # (tie-breaker terms contribute about TIE_WEIGHT * (40 + 4 + 40 - 15))
    b[1] = -5.0 - TIE_WEIGHT * 69.0
    return {"filters": filters, "V": V, "b": b}
