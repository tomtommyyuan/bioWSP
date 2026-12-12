import numpy as np

IDX = {"A": 0, "C": 1, "G": 2, "U": 3}
L = 101


def exact(motif, mismatch=-4.0):
    """Exact-match detector: activation 1 at an exact match, 0 otherwise."""
    w = np.full((len(motif), 4), mismatch)
    for i, c in enumerate(motif):
        w[i, IDX[c]] = 1.0
    return w, -(len(motif) - 1.0)


def filt(weight, bias, pool, start=None, end=None):
    w = np.asarray(weight, float)
    n = L - w.shape[0] + 1
    return {"weight": w, "bias": float(bias), "pool": pool,
            "start": 0 if start is None else int(start),
            "end": n if end is None else int(end)}


def build(features, classes):
    filters, coef = [], []

    def add(f, c):
        filters.append(f)
        coef.append(c)

    # 1. Canonical RBFOX site UGCAUG anywhere (the protein can sit tens of nt off the peak centre).
    w, b = exact("UGCAUG")
    add(filt(w, b, "max"), 1.6)
    # 2. Extra credit for UGCAUG close to the peak centre (+-30 nt).
    add(filt(w, b, "max", 50 - 30 - 2, 50 + 30 - 2), 0.9)
    # 3. Core GCAUG anywhere (presence).
    w, b = exact("GCAUG")
    add(filt(w, b, "max"), 1.2)
    # 4. Number of GCAUG sites (mean * 97 = count); multiple sites raise binding.
    add(filt(w, b, "mean"), 0.45 * (L - 5 + 1))
    # 5. Extended high-affinity form GCAUGU / UGCAUGU.
    w, b = exact("GCAUGU")
    add(filt(w, b, "max"), 0.3)
    # 6. Secondary, weaker RBFOX motifs (GCACG strongest of these).
    w, b = exact("GCACG")
    add(filt(w, b, "max"), 0.55)
    for m in ("GCUUG", "GUAUG", "GAAUG", "GCAUU"):
        w, b = exact(m)
        add(filt(w, b, "max"), 0.15)
    # 7. Mild U / GU-richness around the centre (RBFOX2 eCLIP peaks lean U/GU-rich, intronic).
    wu = np.array([[0.0, 0.0, 0.4, 1.0]])
    add(filt(wu, 0.0, "mean", 20, 81), 0.8)
    # 8. Slight penalty for CpG density (GC-rich, structured windows are less accessible).
    wgc = np.zeros((2, 4)); wgc[0, IDX["C"]] = 1; wgc[1, IDX["G"]] = 1
    add(filt(wgc, -1.0, "mean"), -2.0)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coef)
    b = np.array([0.0, -1.0])
    return {"filters": filters, "V": V, "b": b}
