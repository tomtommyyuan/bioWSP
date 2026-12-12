import numpy as np

LETTERS = "ACGU"
L = 101


def _exact(kmer, extra=0.0):
    """One-hot filter for kmer; with bias -(w-1) it outputs 1 only on an exact match
    (extra > 0 lets one-mismatch hits through with activation `extra`)."""
    w = len(kmer)
    W = np.zeros((w, 4))
    for i, ch in enumerate(kmer):
        W[i, LETTERS.index(ch)] = 1.0
    bias = -(w - 1) + extra
    return W, bias


def _filt(kmer, pool, start=None, end=None, extra=0.0):
    W, bias = _exact(kmer, extra)
    w = W.shape[0]
    s = 0 if start is None else start
    e = (L - w + 1) if end is None else min(end, L - w + 1)
    return {"weight": W, "bias": float(bias), "pool": pool, "start": int(s), "end": int(e)}


def build(features, classes):
    filters = []
    coefs = []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    n5 = L - 5 + 1  # positions for a 5-mer over the full window

    # --- Primary RBFOX motif: (U)GCAUG -----------------------------------------
    add(_filt("GCAUG", "max"), 2.0)                     # any GCAUG in window
    add(_filt("GCAUG", "max", 25, 72), 1.0)             # GCAUG near the peak centre
    add(_filt("GCAUG", "mean"), 0.7 * n5)               # each extra copy adds ~0.7
    add(_filt("UGCAUG", "max"), 0.8)                    # canonical hexamer
    add(_filt("GCAUGU", "max"), 0.3)                    # favoured 3' flank (UGCAUGU)
    add(_filt("UGCAUGU", "max"), 0.2)

    # --- Secondary / weaker sites (GCACG strongest of these) -------------------
    add(_filt("GCACG", "max"), 0.7)
    add(_filt("GCACG", "mean"), 0.3 * n5)
    add(_filt("UGCACG", "max"), 0.2)
    for k, c in [("GCUUG", 0.15), ("GUUUG", 0.12), ("GAUUG", 0.12),
                 ("GCAUU", 0.12), ("GUGUG", 0.10), ("UGCAU", 0.15)]:
        add(_filt(k, "max"), c)
        add(_filt(k, "mean", 25, 76), c * 0.3 * 47)

    # --- Weak compositional context: U / GU-rich surroundings ------------------
    Wu = np.array([[0.0, 0.0, 0.0, 1.0]])
    add({"weight": Wu, "bias": 0.0, "pool": "mean", "start": 0, "end": L}, 1.0)
    Wgu = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    add({"weight": Wgu, "bias": -1.0, "pool": "mean", "start": 0, "end": L - 1}, 1.0)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(coefs)
    b = np.array([0.0, -1.0])
    return {"filters": filters, "V": V, "b": b}
