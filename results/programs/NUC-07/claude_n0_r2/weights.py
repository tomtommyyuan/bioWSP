import numpy as np

# Column order of the one-hot input.
A, C, G, T = 0, 1, 2, 3
L = 1000


def _filt(w, bias, pool="mean", start=0, end=None):
    w = np.asarray(w, dtype=float)
    if end is None:
        end = L - w.shape[0] + 1
    return {"weight": w, "bias": float(bias), "pool": pool, "start": int(start), "end": int(end)}


def build(features, classes):
    """H3K4me3 in K562 sits overwhelmingly on CpG-island promoters.

    Features (all hand-set, no fitting):
      0  CpG dinucleotide frequency over the window (mean of a 'CG' detector)
      1  G+C content over the window
      2  local GC-rich stretches: relu(#GC in 24 bp - 16), mean-pooled
      3..31  CpG *pairs* at spacing d = 2..30 bp (C G ... C G), mean-pooled:
             a measure of CpG clustering, which is what defines a CpG island
             and separates it from scattered CpGs in GC-rich bulk DNA or repeats.
    """
    filters = []
    coef = []

    # 0: CpG frequency
    f = np.zeros((2, 4)); f[0, C] = 1; f[1, G] = 1
    filters.append(_filt(f, -1.0)); coef.append(40.0)

    # 1: GC content
    f = np.zeros((1, 4)); f[0, C] = 1; f[0, G] = 1
    filters.append(_filt(f, 0.0)); coef.append(1.5)

    # 2: local GC-rich stretches (>16 of 24 bp G/C), scaled to ~[0, 1]
    f = np.zeros((24, 4)); f[:, C] = 1.0 / 8; f[:, G] = 1.0 / 8
    filters.append(_filt(f, -16.0 / 8)); coef.append(0.5)

    # 3..: CpG pairs at spacing d (fires 1 only when both CpGs present)
    for d in range(2, 31):
        f = np.zeros((d + 2, 4))
        f[0, C] = 1; f[1, G] = 1; f[d, C] = 1; f[d + 1, G] = 1
        filters.append(_filt(f, -3.0)); coef.append(20.0)  # weight 20 on summed pair rate

    coef = np.array(coef)
    K = len(filters)
    V = np.zeros((2, K))
    V[1] = coef
    b = np.array([0.0, -2.0])
    return {"filters": filters, "V": V, "b": b}
