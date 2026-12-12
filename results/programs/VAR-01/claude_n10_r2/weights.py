import numpy as np

# Letter order A, C, G, T.
BG = 0.25


def _lo(p, floor=1e-3):
    """log2 odds vs uniform background for a probability row [A, C, G, T]."""
    p = np.asarray(p, dtype=float)
    p = np.maximum(p, floor)
    p = p / p.sum()
    return np.log2(p / BG)


# ---------------------------------------------------------------- 5' splice site (donor)
# 9-mer: exon -3,-2,-1 | intron +1..+6 (consensus MAG|GTRAGT), frequencies from
# human donor compilations (approximate).
DONOR_ROWS = [
    [0.33, 0.36, 0.19, 0.12],   # -3
    [0.62, 0.11, 0.13, 0.14],   # -2
    [0.10, 0.03, 0.79, 0.08],   # -1
    None,                       # +1 G (hard)
    None,                       # +2 T (hard; C = minor GC donor)
    [0.60, 0.03, 0.34, 0.03],   # +3
    [0.70, 0.08, 0.10, 0.12],   # +4
    [0.06, 0.05, 0.80, 0.09],   # +5
    [0.16, 0.15, 0.20, 0.49],   # +6
]


def donor_pwm():
    w = np.zeros((9, 4))
    for i, row in enumerate(DONOR_ROWS):
        if row is not None:
            w[i] = _lo(row)
    w[3] = [-12.0, -12.0, 2.0, -12.0]   # +1 G
    w[4] = [-12.0, -3.0, -12.0, 2.0]    # +2 T (GC donors tolerated, weaker)
    return w


# ---------------------------------------------------------------- 3' splice site (acceptor)
# 23-mer: intron -20..-1 | exon +1..+3. Polypyrimidine tract, YAG|G.
PPT_SCALE = 1.0   # (0.5 tested on dev: AUPRC 0.341 -> 0.330)
ESR_SCALE = 1.0   # (2.0 tested on dev: AUPRC 0.341 -> 0.332)
SAT = -0.8        # slope change above the upper threshold of each splice-site score


def acceptor_pwm():
    rows = []
    for pos in range(-20, 0):
        if pos <= -16:
            rows.append([0.17, 0.30, 0.18, 0.35])
        elif pos <= -5:
            rows.append([0.12, 0.32, 0.14, 0.42])
        elif pos == -4:
            rows.append([0.22, 0.30, 0.18, 0.30])
        elif pos == -3:
            rows.append(None)
        else:
            rows.append(None)
    rows += [[0.24, 0.13, 0.52, 0.11],   # +1
             [0.25, 0.25, 0.25, 0.25],   # +2
             [0.25, 0.25, 0.25, 0.25]]   # +3
    w = np.zeros((23, 4))
    for i, row in enumerate(rows):
        if row is not None:
            w[i] = _lo(row) * (PPT_SCALE if i < 17 else 1.0)
    w[17] = _lo([0.03, 0.73, 0.005, 0.24], floor=1e-3)   # -3
    w[18] = [2.0, -12.0, -12.0, -12.0]                   # -2 A
    w[19] = [-12.0, -12.0, 2.0, -12.0]                   # -1 G
    return w


def _filt(w, bias, pool, start, end):
    return {"weight": np.asarray(w, dtype=float), "bias": float(bias), "pool": pool,
            "start": int(start), "end": int(end)}


def build(features, classes):
    filters = []
    V = []

    # Donor: filter index 0 sits on exon -3. Last exon base in [99,140] -> t in [97,138].
    dw = donor_pwm()
    d_start, d_end = 95, 141
    # piecewise-linear concave transform of the best donor score:
    # g(s) = relu(s - 3) - 0.5 relu(s - 9)
    for c, v in [(3.0, 1.0), (9.0, SAT)]:
        filters.append(_filt(dw, -c, "max", d_start, d_end))
        V.append(v)

    # Acceptor: filter index 20 sits on exon +1. Exon start in [41,81] -> t in [21,61].
    aw = acceptor_pwm()
    a_start, a_end = 19, 64
    for c, v in [(5.0, 1.0), (12.0, SAT)]:
        filters.append(_filt(aw, -c, "max", a_start, a_end))
        V.append(v)

    # Cryptic-site competition: penalise every donor/acceptor-like site above a high
    # threshold anywhere it could compete, and add the best in-window site back so the
    # real site itself is not penalised:  lam * (relu(S_max - c) - sum_t relu(S_t - c)).
    # (tested on dev: hurt AUPRC, 0.341 -> 0.325; disabled)
    for pwm, c, lam, (ms, me), (ws, we) in []:
        filters.append(_filt(pwm, -c, "max", ms, me))
        V.append(lam)
        filters.append(_filt(pwm, -c, "mean", ws, we))
        V.append(-lam * (we - ws))

    # Exonic splicing regulators. The exon always covers 81..99 and probably covers the
    # surrounding positions; mean-pool motif counts over three nested ranges so that the
    # per-instance weight falls off with the chance a position is exonic.
    # Each entry: (motif or composition weights, strength per instance; + = enhancer).
    motifs = [
        ("GAA", 0.6),    # SR-protein purine-rich enhancer core (GAAGAA family)
        ("AAG", 0.4),
        ("TAG", -0.6),   # hnRNP A1 (UAGGGW) / ESS TAG-containing hexamers
        ("GGG", -0.5),   # exonic G-runs: hnRNP H/F silencing
        ("COMP", 0.3),   # base composition: A enhances, T silences
    ]
    ranges = [((81, 100), 0.5), ((65, 116), 0.3), ((50, 131), 0.2)]
    for (lo, hi), cr in ranges:
        for m, s in motifs:
            if m == "COMP":
                w = np.array([[1.0, 0.0, 0.0, -1.0]]) * s
                bias = 1.0
                L = 1
            else:
                L = len(m)
                w = np.zeros((L, 4))
                for i, ch in enumerate(m):
                    w[i, "ACGT".index(ch)] = 1.0
                bias = -(L - 1)
            st, en = lo, hi - L + 1
            filters.append(_filt(w, bias, "mean", st, en))
            # per-instance effect = s * cr  (composition: weight already carries s)
            V.append(ESR_SCALE * (s if m != "COMP" else 1.0) * cr * (en - st))

    return {"filters": filters,
            "V": np.asarray(V, dtype=float).reshape(1, -1),
            "b": np.zeros(1)}
