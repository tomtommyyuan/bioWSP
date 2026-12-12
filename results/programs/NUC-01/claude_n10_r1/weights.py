import numpy as np

# Column order A, C, G, T.  All matrices are position frequency matrices written from
# textbook knowledge of human 5' splice sites (no data fitting).

# Canonical U2 GT-AG donor, positions -3..+6 (exon -3,-2,-1 | intron +1..+6), consensus MAG|GTRAGT
# (Shapiro & Senapathy 1987; Burge, Tuschl & Sharp 1999).
GT_PFM = np.array([
    # A      C      G      T
    [0.33,  0.36,  0.19,  0.12],   # -3
    [0.60,  0.13,  0.14,  0.13],   # -2
    [0.09,  0.03,  0.80,  0.08],   # -1
    [0.002, 0.002, 0.994, 0.002],  # +1  G
    [0.002, 0.002, 0.002, 0.994],  # +2  T  (GC donors handled by their own filter)
    [0.59,  0.03,  0.36,  0.02],   # +3  R
    [0.70,  0.08,  0.12,  0.10],   # +4  A
    [0.08,  0.05,  0.80,  0.07],   # +5  G
    [0.16,  0.16,  0.20,  0.48],   # +6  T
])
GT_PLUS1 = 3
GT_PRIOR = 0.0                     # ~98.5% of donors

# GC-AG donors (~1% of human donors): weaker +2 compensated by a near-perfect consensus
# AAG|GCAAGT elsewhere (Burset et al. 2000; Thanaraj & Clark 2001).
GC_PFM = np.array([
    [0.35,  0.35,  0.20,  0.10],   # -3
    [0.80,  0.05,  0.10,  0.05],   # -2
    [0.03,  0.02,  0.93,  0.02],   # -1
    [0.002, 0.002, 0.994, 0.002],  # +1  G
    [0.002, 0.994, 0.002, 0.002],  # +2  C
    [0.85,  0.03,  0.10,  0.02],   # +3  A
    [0.80,  0.07,  0.08,  0.05],   # +4  A
    [0.05,  0.03,  0.90,  0.02],   # +5  G
    [0.15,  0.15,  0.15,  0.55],   # +6  T
])
GC_PLUS1 = 3
GC_PRIOR = np.log(0.01)

# U12-type (minor spliceosome) donors, positions +1..+8: highly conserved [AG]TATCCTT
# (Hall & Padgett 1994; Burge et al. 1998). ~0.35% of introns.
U12_PFM = np.array([
    [0.50,  0.002, 0.496, 0.002],  # +1  A (AT-AC) or G (GT-AG U12)
    [0.01,  0.01,  0.01,  0.97],   # +2  T
    [0.97,  0.01,  0.01,  0.01],   # +3  A
    [0.01,  0.01,  0.01,  0.97],   # +4  T
    [0.01,  0.97,  0.01,  0.01],   # +5  C
    [0.02,  0.95,  0.01,  0.02],   # +6  C
    [0.05,  0.05,  0.05,  0.85],   # +7  T
    [0.10,  0.10,  0.10,  0.70],   # +8  T
])
U12_PLUS1 = 0
U12_PRIOR = np.log(0.0035)

BACKGROUND = np.array([0.29, 0.21, 0.21, 0.29])  # human genome base composition

# Window convention (located with dev evaluations 2-4): the first intronic base (+1) of a
# plus-strand donor sits at index 301; for a minus-strand donor (seen reverse-complemented)
# the complement of +1 sits at index 299.
FWD_PLUS1 = 301
REV_PLUS1 = 299

RELU_MARGIN = 3.0 # bias offset so that nearly every motif-compatible k-mer passes the relu


def log_odds(pfm, bg=BACKGROUND, floor=1e-3):
    p = np.maximum(pfm, floor)
    p = p / p.sum(axis=1, keepdims=True)
    return np.log(p / bg[None, :])


def revcomp(w):
    # reverse rows and swap A<->T, C<->G (columns A,C,G,T -> T,G,C,A)
    return w[::-1, ::-1].copy()


def motif_filters(pfm, plus1, prior):
    """Forward and reverse-complement filters pinned to the donor position."""
    W = log_odds(pfm)
    w = W.shape[0]
    bias = float(prior + RELU_MARGIN)
    fs = FWD_PLUS1 - plus1
    rs = REV_PLUS1 - (w - 1 - plus1)
    return [
        {"weight": W, "bias": bias, "pool": "max", "start": fs, "end": fs + 1},
        {"weight": revcomp(W), "bias": bias, "pool": "max", "start": rs, "end": rs + 1},
    ]


def build(features, classes):
    filters = []
    filters += motif_filters(GT_PFM, GT_PLUS1, GT_PRIOR)
    filters += motif_filters(GC_PFM, GC_PLUS1, GC_PRIOR)
    filters += motif_filters(U12_PFM, U12_PLUS1, U12_PRIOR)

    # (A mean-pooled GC-content feature was tried and lowered dev AUROC: 0.9949 -> 0.9936.)
    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = 1.0                   # every p_k is a (clipped) log-likelihood ratio for "donor"
    b = np.array([0.0, -2.5 - RELU_MARGIN])   # decision threshold on the summed evidence
    return {"filters": filters, "V": V, "b": b}
