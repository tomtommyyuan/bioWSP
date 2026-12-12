import numpy as np

# Human 5' splice site (donor) position frequency matrix, from the classic
# literature consensus (Shapiro & Senapathy 1987; Burge, Tuschl & Sharp 1999):
#   exon ... -3 -2 -1 | +1 +2 +3 +4 +5 +6 ... intron
#             M  A  G |  G  T  R  A  G  T
# Columns: A, C, G, T.
DONOR_PFM = np.array([
    [0.30, 0.30, 0.20, 0.20],  # -4 (weak)
    [0.33, 0.36, 0.18, 0.13],  # -3
    [0.60, 0.13, 0.14, 0.13],  # -2
    [0.09, 0.04, 0.78, 0.09],  # -1
    [0.001, 0.001, 0.997, 0.001],  # +1  G
    [0.001, 0.010, 0.001, 0.988],  # +2  T (rare GC introns)
    [0.60, 0.03, 0.34, 0.03],  # +3  R
    [0.70, 0.08, 0.12, 0.10],  # +4  A
    [0.07, 0.05, 0.80, 0.08],  # +5  G
    [0.15, 0.17, 0.19, 0.49],  # +6  T
    [0.27, 0.20, 0.23, 0.30],  # +7 (weak)
])
GT_INDEX = 4          # row of the +1 G in DONOR_PFM
BACKGROUND = np.array([0.29, 0.21, 0.21, 0.29])  # human genome base composition
CENTER = 300          # expected position of the exon-intron boundary


def log_odds(pfm, floor=0.003):
    p = np.maximum(pfm, floor)
    p = p / p.sum(axis=1, keepdims=True)
    return np.log2(p / BACKGROUND)


def revcomp(w):
    # reverse rows, complement columns (A<->T, C<->G with ACGT order)
    return w[::-1, ::-1].copy()


def build(features, classes):
    pwm = log_odds(DONOR_PFM)
    w = pwm.shape[0]
    rc = revcomp(pwm)
    half = 0  # tolerance (bp) on where the boundary lies
    G_FWD = 301   # expected index of the intron +1 G (forward-strand donors)
    C_RC = 299    # expected index of the complement of +1 G (minus-strand donors)

    # forward: +1 G at position g = t + GT_INDEX
    f_start = G_FWD - half - GT_INDEX
    f_end = G_FWD + half - GT_INDEX + 1
    # reverse complement: the +1 G maps to filter row w-1-GT_INDEX (a C on the plus strand)
    r_idx = w - 1 - GT_INDEX
    r_start = C_RC - half - r_idx
    r_end = C_RC + half - r_idx + 1

    filters, v = [], []
    # Per strand, a convex increasing function of the PWM log-odds score s built
    # from hinges: f(s) = 0.05*relu(s+20) + relu(s+2) + relu(s-3) + 2*relu(s-7).
    # Sites lacking GT on a strand score below -2 and add (almost) nothing, so
    # the sum over the two strands behaves like max(forward, reverse).
    hinges = ((20.0, 0.05), (2.0, 1.0), (-3.0, 1.0), (-7.0, 2.0))
    for wt, (s, e) in ((pwm, (f_start, f_end)), (rc, (r_start, r_end))):
        for bias, vk in hinges:
            filters.append({"weight": wt, "bias": bias, "pool": "max",
                            "start": int(s), "end": int(e)})
            v.append(vk)
    # Context: windows around real exon-intron boundaries are GC-richer
    # (exons ~50% GC, genic regions ~45%) than random genomic windows (~41%).
    # GC fraction of the whole window, strand-symmetric.
    filters.append({"weight": np.array([[0.0, 1.0, 1.0, 0.0]]), "bias": 0.0,
                    "pool": "mean", "start": 0, "end": 600})
    GC_W, GC_BG = 10.0, 0.41
    v.append(GC_W)
    v = np.array(v)
    V = np.stack([np.zeros(len(v)), v])
    # decision threshold at s = 0 on the best strand (posterior odds 1 under
    # the PWM-vs-background model); the other strand's graded term is ~0.05*7
    b = np.array([0.0, -(0.05 * 20 + 2.0) - 0.05 * 7.0 - GC_W * GC_BG])
    return {"filters": filters, "V": V, "b": b}
