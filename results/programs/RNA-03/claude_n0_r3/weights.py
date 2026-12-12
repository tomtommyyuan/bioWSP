import numpy as np

# Letter order A, C, G, U
IDX = {"A": 0, "C": 1, "G": 2, "U": 3}
L = 101


def pwm(seq, match=1.0, mismatch=-3.0, soft=None):
    """Consensus -> (w,4) weight matrix. `soft` maps position -> dict of letter weights overriding the default."""
    w = np.full((len(seq), 4), mismatch, dtype=float)
    for i, ch in enumerate(seq):
        if ch == "N":
            w[i, :] = 0.0
        else:
            w[i, IDX[ch]] = match
    if soft:
        for i, d in soft.items():
            w[i, :] = 0.0
            for ch, v in d.items():
                w[i, IDX[ch]] = v
    return w


def filt(weight, bias, pool="max", start=None, end=None):
    w = np.asarray(weight, dtype=float)
    d = {"weight": w, "bias": float(bias), "pool": pool}
    d["start"] = 0 if start is None else int(start)
    d["end"] = (L - w.shape[0] + 1) if end is None else int(end)
    return d


def build(features, classes):
    filters, coefs = [], []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    # 1. Canonical RBFOX core GCAUG (exact): activation 1 if present anywhere.
    gcaug = pwm("GCAUG")
    add(filt(gcaug, -4.0, "max"), 1.6)

    # 2. Full high-affinity element UGCAUG (exact), with bonus for 3' U (UGCAUGU).
    ugcaug = pwm("UGCAUGN", soft={6: {"U": 0.3}})
    add(filt(ugcaug, -5.0, "max"), 1.4)

    # 3. Number of GCAUG sites (clusters of Rbfox sites are bound more strongly).
    #    mean over ~97 positions: each site adds ~1/97.
    add(filt(gcaug, -4.0, "mean"), 45.0)

    # 4. GCAUG near the peak centre (within ~+-20 nt).
    add(filt(gcaug, -4.0, "max", start=30, end=67), 0.6)

    # 5. Secondary, intermediate-affinity Rbfox motifs (Begg et al. 2020 / RBNS).
    add(filt(pwm("GCACG"), -4.0, "max"), 0.7)
    add(filt(pwm("GCUUG"), -4.0, "max"), 0.35)
    add(filt(pwm("GAAUG"), -4.0, "max"), 0.15)
    add(filt(pwm("GUAUG"), -4.0, "max"), 0.15)
    add(filt(pwm("GCAUU"), -4.0, "max"), 0.15)

    # 6. Count of secondary GCACG sites.
    add(filt(pwm("GCACG"), -4.0, "mean"), 15.0)

    # 7. Weak compositional prior: U/G-rich intronic-like context common around
    #    Rbfox sites; mild preference for UG dinucleotides (mean pool).
    ug = np.array([[0, 0, 0, 1.0], [0, 0, 1.0, 0]])
    add(filt(ug, -1.0, "mean"), 1.5)
    # U content
    u1 = np.array([[-0.0, 0, 0, 1.0]])
    add(filt(u1, -0.0, "mean"), 0.5)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(coefs)
    b = np.zeros(2)
    return {"filters": filters, "V": V, "b": b}
