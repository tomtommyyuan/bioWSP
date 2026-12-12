"""Hand-written GOR-like secondary-structure model (no training).

Every number below is a constant written from textbook knowledge of amino-acid
conformational preferences (Chou-Fasman / DSSP-based propensity tables),
helix capping and proline rules, hydrophobic periodicity, and class priors.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Approximate background composition of globular proteins (%).
FREQ = dict(A=8.3, R=5.5, N=4.1, D=5.5, C=1.4, Q=3.9, E=6.7, G=7.1, H=2.3, I=5.9,
            L=9.7, K=5.8, M=2.4, F=3.9, P=4.7, S=6.6, T=5.3, W=1.1, Y=2.9, V=6.9)

# Propensity (frequency in class / overall frequency), DSSP-style 3-state.
P_HELIX = dict(A=1.39, R=1.17, N=0.75, D=0.86, C=0.73, Q=1.27, E=1.41, G=0.47, H=0.92,
               I=1.06, L=1.30, K=1.15, M=1.31, F=1.00, P=0.38, S=0.78, T=0.78, W=1.03,
               Y=0.93, V=0.90)
P_STRAND = dict(A=0.75, R=0.95, N=0.60, D=0.50, C=1.25, Q=0.90, E=0.70, G=0.75, H=1.05,
                I=1.80, L=1.15, K=0.80, M=1.10, F=1.45, P=0.45, S=0.90, T=1.20, W=1.35,
                Y=1.45, V=1.90)
PRIOR = np.array([0.318, 0.216, 0.466])

# Fauchere-Pliska hydrophobicity.
HYD = dict(A=0.31, R=-1.01, N=-0.60, D=-0.77, C=1.54, Q=-0.22, E=-0.64, G=0.0, H=0.13,
           I=1.80, L=1.70, K=-0.99, M=1.23, F=1.79, P=0.72, S=-0.04, T=0.26, W=2.25,
           Y=0.96, V=1.22)

CFG = dict(
    lam=0.55,            # scale of summed log-odds (neighbours are correlated)
    sig=(4.0, 2.5, 3.0),  # helix / strand / coil window widths (gaussian sigma)
    half=(7, 5, 6),
    bias=(0.0, 0.4, 0.0),  # extra per-class offsets added to log priors
    term=0.25,           # coil bonus per missing residue near chain ends
    asym=True,
    hm_helix=0.12,       # weight of helical hydrophobic moment (per unit)
    hm_strand=0.16,    # weight of strand alternation moment
    hm_helix_long=0.06,  # same, over a 17-residue window (~5 turns)
    region=0.0,        # push per sd of excess class evidence in a region
)


def vec(d):
    return np.array([d[a] for a in AA], dtype=float)


def log_odds():
    f = vec(FREQ); f = f / f.sum()
    ph, pe = vec(P_HELIX), vec(P_STRAND)
    pc = (1.0 - PRIOR[0] * ph - PRIOR[1] * pe) / PRIOR[2]
    L = np.log(np.stack([ph, pe, pc]))
    L = L - (L @ f)[:, None]  # zero mean under background composition
    return L


def class_filter(k, L, cfg):
    h = cfg["half"][k]
    s = cfg["sig"][k]
    w = 2 * h + 1
    W = np.zeros((w, 20))
    for i in range(w):
        j = i - h
        g = np.exp(-0.5 * (j / s) ** 2)
        row = L[k].copy()
        if cfg["asym"] and k == 0:
            # helix: N-cap residues (S,T,D,N) and Pro tolerated before t,
            # Pro after t breaks the helix; Gly tolerated after t (C' position).
            for a in "STDN":
                if j < 0 and row[IDX[a]] < 0:
                    row[IDX[a]] *= 0.5
            if j < 0:
                row[IDX["P"]] *= 0.5
            elif 1 <= j <= 5:
                row[IDX["P"]] -= 0.6
            if j > 0:
                row[IDX["G"]] *= 0.6
            # D/E favoured at the N-terminal part, K/R at the C-terminal part
            if j > 0:
                row[IDX["D"]] += 0.10; row[IDX["E"]] += 0.05
                row[IDX["K"]] -= 0.05; row[IDX["R"]] -= 0.05
            elif j < 0:
                row[IDX["D"]] -= 0.10; row[IDX["E"]] -= 0.05
                row[IDX["K"]] += 0.05; row[IDX["R"]] += 0.05
        if k == 1 and j != 0 and abs(j) <= 2:
            row[IDX["P"]] -= 0.2
        W[i] = cfg["lam"] * g * row
    return W


def build(features=None, classes=None, cfg=None):
    cfg = dict(CFG, **(cfg or {}))
    L = log_odds()
    filters, Vcols = [], []
    BIG = 50.0

    # 1-3: linear GOR-like class scores (bias keeps relu in its linear range)
    for k in range(3):
        filters.append(dict(weight=class_filter(k, L, cfg), bias=BIG, pool="none", window=1))
        col = np.zeros(3); col[k] = 1.0
        Vcols.append(col)

    # 4: number of missing residues in a 9-window (chain ends) -> coil
    filters.append(dict(weight=-np.ones((9, 20)), bias=9.0, pool="none", window=1))
    Vcols.append(np.array([0.0, 0.0, cfg["term"]]))

    fr = vec(FREQ) / vec(FREQ).sum()
    hyd = vec(HYD) - (vec(HYD) @ fr)
    var_h = float(((hyd ** 2) @ fr))
    offset = np.zeros(3)  # expected feature contribution on random sequence
    # helical hydrophobic moment: 6 phases of a 100-degree periodicity, w=11.
    # sum over phases of relu(projection) ~ 2 * |moment|.
    for hh, sg, wt in ((5, 4.0, cfg["hm_helix"]), (8, 6.0, cfg["hm_helix_long"])):
        if not wt:
            continue
        g = np.exp(-0.5 * (np.arange(-hh, hh + 1) / sg) ** 2)
        for p in range(6):
            ph = p * np.pi / 3
            W = np.zeros((2 * hh + 1, 20))
            for i in range(2 * hh + 1):
                j = i - hh
                W[i] = hyd * np.cos(np.deg2rad(100) * j + ph) * g[i]
            filters.append(dict(weight=W, bias=0.0, pool="mean", window=3))
            Vcols.append(np.array([wt, 0.0, 0.0]))
        offset[0] += wt * 6 * np.sqrt(var_h * (g ** 2).sum() / 2) / np.sqrt(2 * np.pi)
    # strand alternation (180-degree) moment: relu(+alt) + relu(-alt) = |alt|
    if cfg["hm_strand"]:
        g = np.exp(-0.5 * (np.arange(-3, 4) / 2.5) ** 2)
        for sgn in (1, -1):
            W = np.zeros((7, 20))
            for i in range(7):
                j = i - 3
                W[i] = sgn * hyd * (-1) ** j * g[i]
            filters.append(dict(weight=W, bias=0.0, pool="mean", window=3))
            Vcols.append(np.array([0.0, cfg["hm_strand"], 0.0]))
        offset[1] += cfg["hm_strand"] * 2 * np.sqrt(var_h * (g ** 2).sum()) / np.sqrt(2 * np.pi)

    # region detectors: relu(class-vs-rest evidence - 1 sd), mean-pooled, so that
    # stretches with consistently strong evidence get an extra push.
    if cfg["region"]:
        Ws = [class_filter(k, L, cfg) for k in range(3)]
        hmax = max(cfg["half"])
        P = []
        for W in Ws:
            pad = hmax - (W.shape[0] - 1) // 2
            P.append(np.pad(W, ((pad, pad), (0, 0))))
        for k, win in ((0, 7), (1, 5)):
            others = [P[o] for o in range(3) if o != k]
            D = P[k] - 0.5 * (others[0] + others[1])
            mu = (D @ fr).sum()
            sd = np.sqrt((((D - (D @ fr)[:, None]) ** 2) @ fr).sum())
            filters.append(dict(weight=D, bias=-(mu + sd), pool="mean", window=win))
            col = np.zeros(3); col[k] = cfg["region"] / sd
            Vcols.append(col)
            # E[relu(N(0,1) - 1)] = 0.0833
            offset[k] += cfg["region"] * 0.0833

    V = np.stack(Vcols, axis=1)
    b = np.log(PRIOR) + np.array(cfg["bias"]) - offset
    # the BIG offsets of the three linear filters cancel because each enters one row
    # with weight 1: subtract it so scores stay readable.
    b = b - BIG * np.array([V[0, 0], V[1, 1], V[2, 2]])
    return dict(filters=filters, V=V, b=b)
