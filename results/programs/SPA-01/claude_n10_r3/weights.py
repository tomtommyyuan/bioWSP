"""Hand-written cortical layer classifier for DLPFC Visium spots.

Model: a Gaussian nearest-centroid (linear discriminant) classifier with diagonal covariance.
For every marker gene I wrote down, from prior knowledge of the neocortex, a guessed mean
log-normalised expression in each of the 7 classes (L1..L6, WM).  With a shared per-gene
variance s2_g the class log-likelihood is, up to a class-independent term,
    logit_c = sum_g w_g * (x_g * mu_cg - mu_cg^2 / 2) / s2_g
which is linear in x.  w_g is a hand-set reliability / redundancy weight per gene group.
"""
import numpy as np

CLASSES = ["L1", "L2", "L3", "L4", "L5", "L6", "WM"]

# group name -> (group weight, {gene: [L1, L2, L3, L4, L5, L6, WM] guessed mean of ln(1+1e4*c/N)})
GROUPS = {
    # oligodendrocytes / myelin: rises steeply with depth, maximal in white matter
    "oligo": (0.45, {
        "MBP":     [2.4, 2.0, 2.3, 2.8, 3.3, 3.9, 5.4],
        "PLP1":    [2.2, 1.8, 2.1, 2.6, 3.1, 3.8, 5.4],
        "MOBP":    [0.6, 0.4, 0.6, 0.9, 1.4, 2.0, 3.5],
        "CRYAB":   [1.0, 0.6, 0.7, 0.9, 1.3, 1.8, 3.3],
        "MAG":     [0.15, 0.1, 0.15, 0.25, 0.4, 0.7, 1.6],
        "MOG":     [0.1, 0.05, 0.1, 0.15, 0.3, 0.5, 1.3],
        "CLDN11":  [0.3, 0.2, 0.3, 0.4, 0.7, 1.1, 2.4],
        "ERMN":    [0.3, 0.2, 0.3, 0.4, 0.7, 1.0, 2.2],
        "TF":      [0.4, 0.3, 0.4, 0.6, 0.9, 1.3, 2.8],
        "CNP":     [0.5, 0.4, 0.5, 0.7, 1.0, 1.3, 2.4],
        "SCD":     [0.6, 0.5, 0.6, 0.8, 1.0, 1.3, 2.5],
        "APOD":    [1.0, 0.5, 0.6, 0.7, 0.9, 1.3, 2.6],
        "QDPR":    [0.4, 0.3, 0.3, 0.4, 0.6, 0.8, 1.8],
        "SEPT4":   [0.4, 0.3, 0.3, 0.4, 0.6, 0.9, 2.0],
        "TMEM144": [0.1, 0.05, 0.1, 0.15, 0.25, 0.4, 1.1],
        "OPALIN":  [0.05, 0.02, 0.05, 0.08, 0.15, 0.3, 0.9],
        "ENPP2":   [0.2, 0.1, 0.15, 0.2, 0.3, 0.5, 1.4],
    }),
    # astrocytes of the glia limitans, leptomeninges, vessels at the pial surface
    "pia_astro": (0.8, {
        "GFAP":    [2.6, 1.0, 0.7, 0.6, 0.7, 1.0, 2.2],
        "AQP4":    [1.9, 1.0, 0.8, 0.8, 0.8, 0.9, 1.2],
        "CLU":     [3.0, 2.4, 2.2, 2.2, 2.2, 2.2, 2.3],
        "SPARCL1": [2.8, 2.4, 2.3, 2.3, 2.2, 2.1, 1.6],
        "PTGDS":   [2.6, 1.3, 1.2, 1.3, 1.5, 1.8, 2.6],
        "MGP":     [1.2, 0.4, 0.3, 0.3, 0.3, 0.3, 0.5],
        "VIM":     [1.4, 0.6, 0.5, 0.5, 0.5, 0.6, 0.9],
        "APOE":    [2.6, 1.8, 1.6, 1.5, 1.5, 1.6, 1.9],
        "FABP7":   [0.5, 0.2, 0.15, 0.15, 0.15, 0.15, 0.2],
        "MSX1":    [0.4, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05],
        "RELN":    [0.6, 0.25, 0.15, 0.1, 0.1, 0.1, 0.05],
        "CXCL14":  [1.0, 1.0, 0.5, 0.3, 0.25, 0.25, 0.1],
    }),
    # pan-neuronal / excitatory neuron genes: low in L1 (few somata) and WM
    "neuron": (0.5, {
        "SNAP25":  [2.8, 3.9, 4.1, 4.1, 3.9, 3.6, 1.9],
        "NRGN":    [2.4, 4.0, 3.9, 3.5, 3.1, 2.8, 1.2],
        "SYT1":    [1.6, 2.7, 2.9, 2.9, 2.7, 2.4, 0.9],
        "CAMK2N1": [1.8, 3.3, 3.3, 3.0, 2.7, 2.4, 0.9],
        "ENC1":    [1.3, 2.9, 2.9, 2.7, 2.3, 2.0, 0.6],
        "VSNL1":   [1.1, 2.7, 2.7, 2.4, 2.1, 1.7, 0.5],
        "CALM1":   [3.5, 4.2, 4.3, 4.3, 4.2, 4.0, 2.8],
        "SLC17A7": [0.4, 1.2, 1.3, 1.2, 1.1, 0.9, 0.2],
        "CAMK2A":  [0.8, 1.8, 1.8, 1.6, 1.5, 1.3, 0.4],
        "NEFL":    [0.7, 1.2, 1.8, 1.9, 1.8, 1.3, 0.5],
        "NEFM":    [0.5, 1.0, 1.6, 1.7, 1.6, 1.1, 0.4],
        "NEFH":    [0.1, 0.2, 0.6, 0.7, 0.6, 0.35, 0.15],
    }),
    # supragranular (L2/L3) neurons
    "upper": (1.0, {
        "HPCAL1":  [0.8, 2.0, 1.4, 0.9, 0.7, 0.6, 0.3],
        "LAMP5":   [0.6, 1.3, 0.9, 0.5, 0.4, 0.5, 0.1],
        "CUX2":    [0.1, 0.5, 0.5, 0.35, 0.15, 0.1, 0.02],
        "CARTPT":  [0.3, 1.1, 1.0, 0.35, 0.2, 0.1, 0.05],
        "CALB1":   [0.4, 0.9, 0.65, 0.3, 0.2, 0.15, 0.05],
        "LINC00507": [0.05, 0.4, 0.6, 0.3, 0.1, 0.05, 0.02],
        "FREM3":   [0.05, 0.3, 0.4, 0.2, 0.1, 0.05, 0.02],
        "ADCYAP1": [0.1, 0.3, 0.4, 0.2, 0.2, 0.1, 0.02],
        "C1QL2":   [0.1, 0.5, 0.4, 0.2, 0.1, 0.05, 0.02],
    }),
    # granular layer 4
    "mid": (1.0, {
        "RORB":    [0.05, 0.1, 0.25, 0.6, 0.35, 0.15, 0.05],
        "PVALB":   [0.05, 0.15, 0.35, 0.6, 0.4, 0.2, 0.05],
    }),
    # infragranular L5 / L6 neurons
    "deep": (1.0, {
        "PCP4":    [0.4, 0.4, 0.6, 1.0, 2.2, 1.5, 0.4],
        "FEZF2":   [0.05, 0.05, 0.1, 0.2, 0.5, 0.35, 0.05],
        "BCL11B":  [0.05, 0.1, 0.15, 0.2, 0.45, 0.35, 0.05],
        "HTR2C":   [0.05, 0.05, 0.1, 0.15, 0.4, 0.3, 0.05],
        "VAT1L":   [0.05, 0.05, 0.1, 0.15, 0.35, 0.15, 0.05],
        "TRABD2A": [0.05, 0.05, 0.1, 0.2, 0.5, 0.4, 0.1],
        "SMYD2":   [0.1, 0.15, 0.2, 0.3, 0.6, 0.5, 0.15],
        "TLE4":    [0.05, 0.05, 0.1, 0.15, 0.35, 0.6, 0.15],
        "NR4A2":   [0.1, 0.1, 0.15, 0.2, 0.3, 0.55, 0.25],
        "SYT6":    [0.02, 0.02, 0.05, 0.1, 0.25, 0.4, 0.05],
        "FOXP2":   [0.05, 0.05, 0.05, 0.1, 0.25, 0.5, 0.1],
        "CTGF":    [0.05, 0.05, 0.05, 0.05, 0.1, 0.3, 0.15],
        "SEMA3E":  [0.02, 0.02, 0.05, 0.1, 0.2, 0.4, 0.05],
        "NTNG2":   [0.05, 0.05, 0.1, 0.2, 0.4, 0.45, 0.1],
        "DIRAS2":  [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.2],
    }),
}

# Class offsets.  OFFSET was set by hand from the dev confusion matrices (the dev section has
# its own class mix, L1-heavy).  The test class mix (TASK.md) differs from the dev mix, so the
# final model adds PRIOR_SCALE * log(test fraction / dev fraction) on top.
PRIOR_SCALE = 1.0
PRIOR = {"L1": 1270, "L2": 1006, "L3": 3520, "L4": 994, "L5": 2675, "L6": 2455, "WM": 2323}
DEV = {"L1": 817, "L2": 305, "L3": 1215, "L4": 369, "L5": 675, "L6": 486, "WM": 354}
OFFSET = {"L1": -3.0, "L2": -1.0, "L3": 0.0, "L4": -1.2, "L5": 0.8, "L6": 1.5, "WM": 5.0}
VAR_FLOOR = 0.25


def gene_var(mu):
    """Approximate per-spot variance of a log-normalised gene with class means mu."""
    m = float(np.mean(mu))
    if m < 1.5:
        v = 1.7 * m - m * m + 0.05
    else:
        v = 0.4
    return max(v, VAR_FLOOR)


def table():
    rows = []
    for gname, (gw, genes) in GROUPS.items():
        for g, mu in genes.items():
            rows.append((g, gw, np.asarray(mu, dtype=float)))
    return rows


# Shared nuisance factors (variance on the log scale): spot-to-spot variation in the cell
# content of a spot (how many neurons / oligodendrocytes / glia sit under it) and a global
# level shift (depth, RNA quality).  They become low-rank terms of the covariance, so the model
# relies less on the absolute level of a whole group and more on the pattern within/between groups.
FACTORS = {"neuron": 0.5, "oligo": 0.5, "pia_astro": 0.3, "upper": 0.15, "deep": 0.15, "mid": 0.0}
GLOBAL_FACTOR = 0.15


MODEL = "pois"
RATE_FLOOR = 0.03

# ---- Poisson-moment model -------------------------------------------------------------
# The table entries are read as log1p(rate), rate = transcripts per 10k UMIs in that class.
# For a spot of depth N the count is Poisson(rate*N/1e4 * biological noise), and the
# expected value / variance of x = ln(1 + 1e4*k/N) are computed exactly.
N0 = 3000.0          # typical UMIs per spot
BIO_SD = 0.35        # independent per-gene log-normal biological noise
DEPTH_LAM = 0.3      # variance of log depth used as nuisance direction
CONTENT_LAM = {"oligo": 0.36, "neuron": 0.25, "pia_astro": 0.25, "upper": 0.1, "deep": 0.1, "mid": 0.05}
GH_Z, GH_W = np.polynomial.hermite_e.hermegauss(7)
GH_W = GH_W / GH_W.sum()


def _log_pois(k, lam):
    from math import lgamma
    lg = np.array([lgamma(v + 1.0) for v in k])
    return k[None, :] * np.log(lam[:, None]) - lam[:, None] - lg[None, :]


def moments(rate, N):
    """E[x], Var[x] for an array of rates (CP10K) at depth N."""
    rate = np.asarray(rate, float)
    lam = np.maximum(rate, 1e-6)[:, None] * N / 1e4 * np.exp(BIO_SD * GH_Z)[None, :]
    lamf = lam.ravel()
    kmax = int(lamf.max() + 12 * np.sqrt(lamf.max()) + 30)
    k = np.arange(kmax + 1, dtype=float)
    p = np.exp(_log_pois(k, lamf))
    xk = np.log1p(1e4 * k / N)
    m1 = (p @ xk).reshape(lam.shape) @ GH_W
    m2 = (p @ (xk * xk)).reshape(lam.shape) @ GH_W
    return m1, m2 - m1 * m1


def build(features, classes):
    if MODEL == "comp":
        return build_comp(features, classes)
    if MODEL == "pois":
        return build_pois(features, classes)
    return build_gauss(features, classes)


def build_pois(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    alias = {"CTGF": ["CTGF", "CCN2"], "SEPT4": ["SEPT4", "SEPTIN4"]}
    C, F = len(classes), len(features)
    order = [CLASSES.index(c) for c in classes]
    cols, R, gws, groups = [], [], [], []
    for gname, (gw, genes) in GROUPS.items():
        for g, mu in genes.items():
            j = next((idx[n] for n in alias.get(g, [g]) if n in idx), None)
            if j is None or j in cols:
                continue
            cols.append(j)
            R.append(np.maximum(np.expm1(np.asarray(mu, float)[order]), RATE_FLOOR))
            gws.append(gw)
            groups.append(gname)
    R = np.array(R)  # (G, C)
    G = len(cols)
    flat = R.ravel()
    M, V = moments(flat, N0)
    M, V = M.reshape(G, C), V.reshape(G, C)
    h = 0.3
    Mup, _ = moments(flat * np.exp(h), N0)
    Mdn, _ = moments(flat * np.exp(-h), N0)
    u_rate = ((Mup - Mdn) / (2 * h)).reshape(G, C).mean(axis=1)
    Nup, _ = moments(flat, N0 * np.exp(h))
    Ndn, _ = moments(flat, N0 * np.exp(-h))
    u_depth = ((Nup - Ndn) / (2 * h)).reshape(G, C).mean(axis=1)
    S = np.diag(V.mean(axis=1) / np.array(gws))
    for gname, lam in CONTENT_LAM.items():
        u = np.where(np.array(groups) == gname, u_rate, 0.0)
        S += lam * np.outer(u, u)
    S += DEPTH_LAM * np.outer(u_depth, u_depth)
    P = np.linalg.inv(S)
    A = P @ M
    W0 = np.zeros((C, F))
    b = np.zeros(C)
    for k in range(C):
        W0[k, cols] = A[:, k]
        b[k] = -0.5 * M[:, k] @ A[:, k]
    return _finish(W0, b, classes)


def _finish(W0, b, classes):
    tp, td = sum(PRIOR.values()), sum(DEV.values())
    for k, c in enumerate(classes):
        b[k] += PRIOR_SCALE * np.log((PRIOR[c] / tp) / (DEV[c] / td)) + OFFSET[c]
    b -= b.mean()
    return {"W0": W0, "b": b}


def build_comp(features, classes):
    """Multinomial composition model: logit_c = sum_g w_g x_g log(q_cg), q_c = class-c rates
    renormalised over the marker panel.  Only relative rates matter; no intercept."""
    idx = {g: i for i, g in enumerate(features)}
    alias = {"CTGF": ["CTGF", "CCN2"], "SEPT4": ["SEPT4", "SEPTIN4"]}
    C, F = len(classes), len(features)
    order = [CLASSES.index(c) for c in classes]
    cols, R, ws = [], [], []
    for gname, (gw, genes) in GROUPS.items():
        for g, mu in genes.items():
            j = next((idx[n] for n in alias.get(g, [g]) if n in idx), None)
            if j is None or j in cols:
                continue
            cols.append(j)
            R.append(np.maximum(np.expm1(np.asarray(mu, float)[order]), RATE_FLOOR))
            ws.append(COMP_W.get(gname, 1.0))
    R = np.array(R)  # (G, C)
    Q = np.log(R) - np.log(R.sum(axis=0, keepdims=True))
    W0 = np.zeros((C, F))
    W0[:, cols] = (np.array(ws)[:, None] * Q).T
    b = np.zeros(C)
    tot = sum(PRIOR.values())
    for k, c in enumerate(classes):
        b[k] += PRIOR_SCALE * np.log(PRIOR[c] / tot) + OFFSET[c]
    b -= b.mean()
    return {"W0": W0, "b": b}


COMP_W = {}


def build_gauss(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    alias = {"CTGF": ["CTGF", "CCN2"], "SEPT4": ["SEPT4", "SEPTIN4"]}
    C, F = len(classes), len(features)
    order = [CLASSES.index(c) for c in classes]
    W0 = np.zeros((C, F))
    b = np.zeros(C)
    cols, mus, d, groups = [], [], [], []
    for gname, (gw, genes) in GROUPS.items():
        for g, mu in genes.items():
            j = None
            for name in alias.get(g, [g]):
                if name in idx:
                    j = idx[name]
                    break
            if j is None or j in cols:
                continue
            mu = np.asarray(mu, dtype=float)[order]
            cols.append(j)
            mus.append(mu)
            d.append(gene_var(mu) / gw)
            groups.append(gname)
    M = np.array(mus)  # (G, C)
    G = len(cols)
    S = np.diag(np.array(d))
    load = np.minimum(1.0, M.mean(axis=1) / 1.5)
    for gname, lam in FACTORS.items():
        u = np.array([load[i] if groups[i] == gname else 0.0 for i in range(G)])
        S += lam * np.outer(u, u)
    S += GLOBAL_FACTOR * np.outer(load, load)
    P = np.linalg.inv(S)
    A = P @ M  # (G, C)
    for k in range(C):
        W0[k, cols] = A[:, k]
        b[k] = -0.5 * M[:, k] @ A[:, k]
    tot = sum(PRIOR.values())
    for k, c in enumerate(classes):
        b[k] += PRIOR_SCALE * np.log(PRIOR[c] / tot) + OFFSET[c]
    b -= b.mean()
    return {"W0": W0, "b": b}
