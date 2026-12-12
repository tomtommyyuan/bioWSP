import numpy as np

# Letter order A, C, G, U
IDX = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}
L = 101


def motif(seq, pool="max", start=None, end=None, mismatch=-4.0):
    """Exact-match detector: activation 1 at a perfect match, 0 otherwise.
    'N' positions are wildcards; '[XY]' style is not used to keep it simple."""
    w = len(seq)
    W = np.full((w, 4), mismatch)
    n_fixed = 0
    for j, ch in enumerate(seq):
        if ch == "N":
            W[j, :] = 0.0
        elif ch == "Y":  # C or U
            W[j, :] = mismatch
            W[j, IDX["C"]] = 1.0
            W[j, IDX["U"]] = 1.0
            n_fixed += 1
        elif ch == "R":  # A or G
            W[j, :] = mismatch
            W[j, IDX["A"]] = 1.0
            W[j, IDX["G"]] = 1.0
            n_fixed += 1
        else:
            W[j, IDX[ch]] = 1.0
            n_fixed += 1
    f = {"weight": W, "bias": -(n_fixed - 1.0), "pool": pool}
    if start is not None:
        f["start"] = max(0, start)
    if end is not None:
        f["end"] = min(L - w + 1, end)
    return f


def composition(letters, pool="mean", start=None, end=None):
    """Single-position filter that fires 1 for any of the given letters."""
    W = np.zeros((1, 4))
    for ch in letters:
        W[0, IDX[ch]] = 1.0
    f = {"weight": W, "bias": 0.0, "pool": pool}
    if start is not None:
        f["start"] = start
    if end is not None:
        f["end"] = end
    return f


def comp_w(wd, pool="mean", start=None, end=None, bias=0.0):
    """Single-position filter with a free weight per letter (bias keeps it above 0)."""
    W = np.zeros((1, 4))
    for ch, v in wd.items():
        W[0, IDX[ch]] = v
    f = {"weight": W, "bias": bias, "pool": pool}
    if start is not None:
        f["start"] = start
    if end is not None:
        f["end"] = end
    return f


def build(features, classes):
    filters = []
    coefs = []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    C0, C1 = 20, 81  # central region (+-30 nt around the peak centre)

    # --- Canonical RBFOX motif (U)GCAUG ---
    add(motif("UGCAUG", "max"), 2.0)                       # present anywhere
    add(motif("UGCAUG", "max", C0, C1), 1.0)              # near the centre
    add(motif("GCAUG", "max"), 2.0)                        # core pentamer anywhere
    add(motif("GCAUG", "max", C0, C1), 1.0)
    n5 = L - 5 + 1
    add(motif("GCAUG", "mean"), 1.0 * n5)                  # +1 per extra copy

    # --- Secondary / weaker RBFOX sites ---
    add(motif("GCACG", "max"), 0.8)
    add(motif("GCACG", "mean"), 0.4 * n5)
    for s in ("GCUUG", "GAUUG", "GUUUG", "GUAUG"):
        add(motif(s, "mean"), 0.15 * n5)

    # --- Weak tie-breaker: G/U richness of the central region ---
    add(comp_w({"U": 0.3, "G": 1.0, "A": -0.5}, "mean", C0, C1, bias=1.0), 6.0)
    add(motif("GGG", "mean"), 0.1 * (L - 3 + 1))

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(coefs)
    # Offset only sets the decision threshold (sensitivity/specificity); ranking is unaffected.
    b = np.array([0.0, -9.0])
    return {"filters": filters, "V": V, "b": b}
