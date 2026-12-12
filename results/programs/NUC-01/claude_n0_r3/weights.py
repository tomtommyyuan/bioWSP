import numpy as np

# Column order A, C, G, T.
# Approximate human splice-donor nucleotide frequencies (literature consensus,
# e.g. Shapiro & Senapathy 1987; Zhang 1998): positions -3..-1 are the last exon
# bases, +1..+6 the first intron bases.  Consensus MAG|GTRAGT.
DONOR_FREQ = np.array([
    # A     C     G     T
    [0.35, 0.36, 0.19, 0.10],   # -3
    [0.62, 0.11, 0.12, 0.15],   # -2
    [0.09, 0.03, 0.80, 0.08],   # -1
    [0.001, 0.001, 0.997, 0.001],  # +1 G (essentially invariant)
    [0.001, 0.008, 0.001, 0.990],  # +2 T (GC donors ~1%)
    [0.60, 0.03, 0.34, 0.03],   # +3
    [0.70, 0.08, 0.12, 0.10],   # +4
    [0.08, 0.05, 0.80, 0.07],   # +5
    [0.16, 0.15, 0.19, 0.50],   # +6
])
BACKGROUND = np.array([0.29, 0.21, 0.21, 0.29])  # human genome is ~41% GC


def donor_pwm():
    lo = np.log2(DONOR_FREQ / BACKGROUND[None, :])
    return np.maximum(lo, -6.0)  # cap penalties so a non-GT gets ~-12 bits


def revcomp(w):
    # reverse positions, complement bases (A<->T, C<->G == reverse columns for ACGT)
    return w[::-1, ::-1].copy()


def build(features, classes):
    pwm = donor_pwm()          # (9, 4); row 3 is the +1 G
    rc = revcomp(pwm)          # row 5 is the C complementary to +1 G
    L = 600
    w = pwm.shape[0]
    # Offset so that typical (even weak) real donors stay positive after relu,
    # while anything lacking the GT dinucleotide (or AC on the reverse strand) is 0.
    bias = 4.0

    filters = []
    # Forward-strand donors: first intron base G expected near index 300.
    # filter start t places the +1 G at t+3.
    def fwd(g_lo, g_hi):
        return {"weight": pwm, "bias": bias, "pool": "max",
                "start": g_lo - 3, "end": g_hi - 3 + 1}

    # Reverse-strand donors: complement of +1 G (a C) at t+5; exon on the right,
    # so the boundary lies just left of the C -> C expected near index 299.
    def rev(c_lo, c_hi):
        return {"weight": rc, "bias": bias, "pool": "max",
                "start": c_lo - 5, "end": c_hi - 5 + 1}

    # Wide windows (robust to the exact centering convention) and narrow windows
    # (positional prior: a site right at the center counts extra).
    filters.append(fwd(288, 312))
    filters.append(rev(287, 311))
    filters.append(fwd(297, 303))
    filters.append(rev(296, 302))

    # GC content of the central region (genic/exonic windows are GC-richer than
    # random genomic sequence); strand-symmetric, mean pooled.
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    filters.append({"weight": gc, "bias": 0.0, "pool": "mean",
                    "start": 150, "end": 450})

    K = len(filters)
    V = np.zeros((2, K))
    # score = logits[1] - logits[0]; put everything on the donor row.
    V[1, 0] = 0.5
    V[1, 1] = 0.5
    V[1, 2] = 1.0
    V[1, 3] = 1.0
    V[1, 4] = 4.0   # GC fraction 0.40 -> 1.6, 0.55 -> 2.2: a mild tie-breaker
    # Threshold: a genuine donor (~7-8 bits + bias 4 => ~11) on one strand plus
    # the background max on the other strand (~4-5) clears this; random windows
    # (~4-6 per wide filter) mostly do not.
    b = np.array([0.0, -16.0])
    for f in filters:
        f["weight"] = np.asarray(f["weight"], dtype=float)
        f["bias"] = float(f["bias"])
    return {"filters": filters, "V": V, "b": b}
