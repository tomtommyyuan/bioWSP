"""Hand-written GOR-style secondary structure model (no training).

Every number below is a constant written from published knowledge of amino-acid
conformational preferences (Chou-Fasman / GOR / modern DSSP-based propensity
tables, helix capping and proline rules, beta-strand hydrophobic alternation,
amphipathic helices) -- nothing is fitted.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Typical amino-acid composition of globular proteins (background).
BG = {
    'A': .083, 'R': .055, 'N': .041, 'D': .055, 'C': .014, 'Q': .039, 'E': .067,
    'G': .071, 'H': .023, 'I': .059, 'L': .097, 'K': .058, 'M': .024, 'F': .039,
    'P': .047, 'S': .066, 'T': .054, 'W': .013, 'Y': .029, 'V': .069,
}

# Propensity P(aa | helix) / P(aa) for DSSP H (approximate consensus of
# Chou-Fasman 1978, Levitt 1978, Williams 1987 and later DSSP-based tables).
P_HELIX = {
    'A': 1.40, 'R': 1.20, 'N': 0.74, 'D': 0.85, 'C': 0.76, 'Q': 1.25, 'E': 1.38,
    'G': 0.47, 'H': 0.95, 'I': 1.05, 'L': 1.30, 'K': 1.16, 'M': 1.30, 'F': 1.01,
    'P': 0.38, 'S': 0.78, 'T': 0.78, 'W': 1.04, 'Y': 0.93, 'V': 0.88,
}
# Propensity P(aa | strand) / P(aa) for DSSP E+B.
P_STRAND = {
    'A': 0.74, 'R': 0.94, 'N': 0.62, 'D': 0.54, 'C': 1.27, 'Q': 0.91, 'E': 0.75,
    'G': 0.74, 'H': 1.02, 'I': 1.65, 'L': 1.10, 'K': 0.83, 'M': 1.05, 'F': 1.38,
    'P': 0.46, 'S': 0.88, 'T': 1.18, 'W': 1.31, 'Y': 1.42, 'V': 1.78,
}
PRIOR = np.array([0.318, 0.216, 0.466])  # helix, strand, coil (from TASK.md)

# Hydrophobicity used for periodicity detectors (roughly Kyte-Doolittle /
# Eisenberg consensus, rescaled to about [-1, 1]).
HYD = {
    'A': 0.3, 'R': -1.0, 'N': -0.7, 'D': -1.0, 'C': 0.6, 'Q': -0.7, 'E': -1.0,
    'G': 0.0, 'H': -0.3, 'I': 1.0, 'L': 1.0, 'K': -1.0, 'M': 0.7, 'F': 1.0,
    'P': -0.5, 'S': -0.3, 'T': 0.0, 'V': 1.0, 'W': 0.6, 'Y': 0.4,
}


def _vec(d):
    return np.array([d[a] for a in AA], dtype=float)


def _tables():
    bg = _vec(BG)
    bg = bg / bg.sum()
    ph = _vec(P_HELIX)
    pe = _vec(P_STRAND)
    ph = ph / (bg @ ph)          # make sum_a P(a) * P(a|H)/P(a) = 1
    pe = pe / (bg @ pe)
    fh, fe, fc = PRIOR
    pc = (1.0 - fh * ph - fe * pe) / fc   # coil propensity by conservation
    return bg, np.log(ph), np.log(pe), np.log(pc)


def _profile(half, tau):
    j = np.arange(-half, half + 1)
    return j, np.exp(-np.abs(j) / tau)


def _linear_filter(lo, half, tau, bg, extra=None):
    """Window filter: weight[j, a] = decay(j) * log-propensity(a), centred so an
    average residue (or a missing one) contributes 0. `extra(j)` may return a
    20-vector of position-specific corrections."""
    j, w = _profile(half, tau)
    W = np.outer(w, lo)
    if extra is not None:
        for r, jj in enumerate(j):
            W[r] += extra(jj)
    W = W - (W @ bg)[:, None]          # background mean 0 at every position
    return W


def build(features, classes):
    bg, lh, le, lc = _tables()
    P, G = IDX['P'], IDX['G']
    S, T, D, N = IDX['S'], IDX['T'], IDX['D'], IDX['N']

    # ---- helix: long window, slow decay; proline rules and capping ----
    def helix_extra(j):
        e = np.zeros(20)
        if 1 <= j <= 4:
            e[P] -= 1.0          # proline after t: t would be inside a helix behind a Pro
        elif j == 0:
            e[P] += 0.2          # Pro is tolerated at N1 (first helical residue)
        elif -3 <= j <= -1:
            e[P] += 0.3          # Pro just before t: t can be in the first turn
        if 1 <= j <= 3:
            e[[S, T, D, N]] -= 0.15   # N-cap residues ahead of t: t precedes a helix
        if -3 <= j <= -1:
            e[[S, T, D, N]] += 0.10   # N-cap behind t: t in the first turn
        if 1 <= j <= 2:
            e[G] -= 0.15         # C' glycine right after t: helix ends at/before t
        return e

    W_h = _linear_filter(lh, 8, 5.0, bg, helix_extra)
    # ---- strand: short window, fast decay ----
    def strand_extra(j):
        e = np.zeros(20)
        if abs(j) == 1:
            e[P] -= 0.2
        return e
    W_e = _linear_filter(le, 6, 2.8, bg, strand_extra)
    # ---- coil: short window; residue before a Pro is not helical ----
    def coil_extra(j):
        e = np.zeros(20)
        if j == 1:
            e[P] += 0.3
        return e
    W_c = _linear_filter(lc, 6, 3.0, bg, coil_extra)

    filters = []
    V_cols = []
    offs = []          # constant contribution of each filter's bias, removed via b

    def add(W, bias, pool, window, vcol):
        filters.append({'weight': W, 'bias': float(bias), 'pool': pool,
                        'window': int(window)})
        V_cols.append(np.asarray(vcol, dtype=float))

    # Linear filters: bias large enough that relu never clips -> exactly linear.
    for W, row in ((W_h, 0), (W_e, 1), (W_c, 2)):
        bias = -W.min(axis=1).sum() + 1.0
        v = np.zeros(3)
        v[row] = 1.0
        add(W, bias, 'mean', 3, v)
        offs.append(v * bias)

    # ---- chain-end detector: positions past the ends count as missing ----
    jj = np.arange(-4, 5)
    endw = np.array([0.15, 0.3, 0.5, 0.8, 0.0, 0.8, 0.5, 0.3, 0.15])
    W_end = np.repeat(endw[:, None], 20, axis=1)
    full = endw.sum()
    add(W_end, 0.0, 'none', 1, [0.0, 0.0, -0.8])
    offs.append(np.array([0.0, 0.0, -0.8]) * full)   # coil gets +0.8 * deficit

    # ---- beta hydrophobic alternation (i, i+2 one face; i+1 the other) ----
    hyd = _vec(HYD)
    alt = np.array([1, -1, 1, -1, 1], dtype=float)
    W_alt = np.outer(alt, hyd) * 0.5
    add(W_alt, -1.0, 'max', 3, [-0.15, 0.35, -0.15])

    # ---- amphipathic helix: hydrophobic at i, i+3, i+4, i+7, i+8, i+11 ----
    pat = np.zeros(12)
    for k in (0, 3, 4, 7, 8, 11):
        pat[k] = 1.0
    for k in (1, 2, 5, 6, 9, 10):
        pat[k] = -1.0
    pat = np.concatenate([pat, [0.0]])    # odd width 13, centred
    W_amp = np.outer(pat, hyd) * 0.3
    add(W_amp, -1.2, 'max', 7, [0.35, -0.1, -0.2])

    K = len(filters)
    V = np.stack(V_cols, axis=1)
    b = np.log(PRIOR) - np.sum(offs, axis=0)
    b[1] += 0.25     # single-sequence GOR methods underpredict strand
    return {'filters': filters, 'V': V, 'b': b}
