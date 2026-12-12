import numpy as np

# Column order A, C, G, T.
BG = np.array([0.29, 0.21, 0.21, 0.29])  # human genome background composition

# Approximate base frequencies at human 3' splice sites (acceptors), from the well-known
# consensus (Y)n N C A G | G: a polypyrimidine tract (-26..-5) that becomes more
# pyrimidine-rich and G-depleted close to the site, -3 mostly C (then T), invariant AG at
# -2/-1, and the first exon base (+1) G-biased. Position labels: -1 is the G of AG,
# +1 the first exonic base (no position 0).
def _freqs():
    rows = []
    rel = list(range(-26, 0)) + [1, 2, 3]
    for o in rel:
        if o <= -21:
            f = [0.15, 0.28, 0.14, 0.43]
        elif o <= -15:
            f = [0.12, 0.30, 0.12, 0.46]
        elif o <= -5:
            f = [0.08, 0.34, 0.07, 0.51]
        elif o == -4:
            f = [0.23, 0.31, 0.19, 0.27]
        elif o == -3:
            f = [0.05, 0.69, 0.01, 0.25]
        elif o == -2:
            f = [0.995, 0.0017, 0.0017, 0.0016]
        elif o == -1:
            f = [0.0017, 0.0017, 0.995, 0.0016]
        elif o == 1:
            f = [0.25, 0.14, 0.49, 0.12]
        elif o == 2:
            f = [0.25, 0.21, 0.20, 0.34]
        else:  # +3
            f = [0.26, 0.24, 0.27, 0.23]
        rows.append(f)
    return rel, np.array(rows, dtype=float)


def _pwm():
    rel, f = _freqs()
    f = f / f.sum(axis=1, keepdims=True)
    w = np.log(f / BG)  # log-odds in nats
    w = np.maximum(w, -6.0)
    return rel, w


def _revcomp(w):
    # reverse positions and complement bases (A<->T, C<->G == column c -> 3-c)
    return w[::-1, ::-1].copy()


def build(features, classes):
    rel, pwm = _pwm()
    W = pwm.shape[0]               # 29
    jG = rel.index(-1)             # index of the AG's G inside the filter (25)
    CENTER = 300                   # site expected near the window middle
    HALF = 15                      # tolerance on the exact site position

    filters = []

    # 1) plus-strand acceptor PWM, max-pooled around the center
    filters.append({"weight": pwm, "bias": 0.0, "pool": "max",
                    "start": CENTER - HALF - jG, "end": CENTER + HALF - jG + 1})

    # 2) minus-strand acceptor (reverse complement: ...exon | CT RRRRR... )
    rc = _revcomp(pwm)
    jC = W - 1 - jG                # index of the C (complement of G at -1)
    cpos = 599 - CENTER            # mirrored center
    filters.append({"weight": rc, "bias": 0.0, "pool": "max",
                    "start": cpos - HALF - jC, "end": cpos + HALF - jC + 1})

    # 3) plus strand: pyrimidine fraction further upstream (branch point / long PPT, -45..-24)
    filters.append({"weight": np.array([[0.0, 1.0, 0.0, 1.0]]), "bias": 0.0, "pool": "mean",
                    "start": CENTER - 45, "end": CENTER - 23})
    # 4) minus strand: purine fraction in the mirrored region
    filters.append({"weight": np.array([[1.0, 0.0, 1.0, 0.0]]), "bias": 0.0, "pool": "mean",
                    "start": cpos + 24, "end": cpos + 46})

    # Readout: score = PWM max (nats, both strands) + small weight on the long-range
    # pyrimidine-richness (about 6 nats per unit fraction, centred at 0.5).
    w_ppt = 6.0
    v = np.array([1.0, 1.0, w_ppt, w_ppt])
    # threshold: a random 600-bp window rarely reaches ~6 nats on either strand near the
    # center; real acceptors typically score ~10+ nats.
    thr = 7.0 + 2 * w_ppt * 0.5
    V = np.vstack([-0.5 * v, 0.5 * v])
    b = np.array([0.5 * thr, -0.5 * thr])
    return {"filters": filters, "V": V, "b": b}
