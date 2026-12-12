import numpy as np

# Column order A, C, G, T.
# Human 5' splice site (donor) nucleotide frequencies, positions relative to the
# exon|intron boundary: exon -6..-1, intron +1..+10 (textbook consensus
# MAG|GURAGU, from Shapiro & Senapathy / Burge-style donor matrices).
DONOR_FREQ = [
    # exon
    (0.27, 0.32, 0.23, 0.18),  # -6
    (0.26, 0.35, 0.20, 0.19),  # -5
    (0.30, 0.34, 0.19, 0.17),  # -4  (slight C/A)
    (0.33, 0.36, 0.18, 0.13),  # -3  M
    (0.60, 0.13, 0.14, 0.13),  # -2  A
    (0.09, 0.03, 0.80, 0.08),  # -1  G
    # intron
    (0.002, 0.002, 0.994, 0.002),  # +1 G (invariant)
    (0.002, 0.012, 0.002, 0.984),  # +2 T (GC donors ~1%)
    (0.60, 0.03, 0.34, 0.03),  # +3 R
    (0.70, 0.08, 0.12, 0.10),  # +4 A
    (0.09, 0.05, 0.79, 0.07),  # +5 G
    (0.16, 0.15, 0.19, 0.50),  # +6 T
    (0.22, 0.17, 0.25, 0.36),  # +7
    (0.22, 0.18, 0.28, 0.32),  # +8
    (0.23, 0.18, 0.27, 0.32),  # +9
    (0.24, 0.19, 0.25, 0.32),  # +10
]
BG = np.array([0.29, 0.21, 0.21, 0.29])  # human genomic background
G_OFFSET = 6  # row of the filter holding the intron +1 G


def donor_pwm():
    f = np.array(DONOR_FREQ, dtype=float)
    f = f / f.sum(axis=1, keepdims=True)
    w = np.log2(f / BG)
    return np.maximum(w, -7.0)  # cap mismatch penalty


def revcomp(w):
    # reverse positions, complement A<->T, C<->G
    return w[::-1, ::-1].copy()


def build(features, classes):
    pwm = donor_pwm()                      # (16, 4)
    L = pwm.shape[0]
    rc = revcomp(pwm)
    # Threshold: a good donor scores ~ +12..+16 bits; random sequence with
    # GT scores ~0; clip below +2 to suppress background noise.
    bias = -2.0

    # Window centre: boundary near position 300 (G of GT at ~299-301).
    # Forward strand: filter start t = posG - G_OFFSET.
    def fwd_range(lo, hi):  # range of G positions [lo, hi]
        return lo - G_OFFSET, hi - G_OFFSET + 1

    # Reverse strand: motif read as revcomp; the +1 G (complement C) sits at
    # filter row L-1-G_OFFSET; window position of that C is mirrored (599-p).
    def rc_range(lo, hi):
        r = L - 1 - G_OFFSET
        plo, phi = 599 - hi, 599 - lo
        return plo - r, phi - r + 1

    filters = []
    # narrow (exact-centre) and wide (tolerant) pools, both strands
    for (lo, hi) in [(298, 302), (288, 312)]:
        s, e = fwd_range(lo, hi)
        filters.append({"weight": pwm, "bias": bias, "pool": "max", "start": s, "end": e})
        s, e = rc_range(lo, hi)
        filters.append({"weight": rc, "bias": bias, "pool": "max", "start": s, "end": e})

    # GC content of the whole window (splice sites lie in gene-dense, GC-richer DNA)
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    filters.append({"weight": gc, "bias": 0.0, "pool": "mean", "start": 0, "end": 600})

    K = len(filters)
    V = np.zeros((2, K))
    # donor-class weights
    V[1, 0:2] = 1.0     # narrow pools
    V[1, 2:4] = 0.5     # wide pools
    V[1, 4] = 4.0       # GC fraction (mild prior)
    b = np.array([0.0, -10.0 - 0.4 * 4.0])
    return {"filters": filters, "V": V, "b": b}
