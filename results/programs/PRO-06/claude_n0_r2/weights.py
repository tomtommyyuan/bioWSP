"""Hand-written GOR-like secondary-structure model (no training).

Filters 0-2: one linear "information" filter per class (helix / strand / coil).
    weight[d, aa] = g_k(d) * ln( P(aa at t+d | class_k at t) / P(aa) )
    built from textbook single-residue propensities (Chou-Fasman / Levitt style,
    DSSP-era values recalled from the literature), a decaying positional profile
    g_k(d) and a few position-specific rules (proline asymmetry in helices,
    helix-dipole charges, N-cap residues).  A large bias keeps the relu linear,
    so these three filters act as a GOR-I / naive-Bayes classifier.
Filters 3-4: chain-terminus detectors (residues past the end contribute nothing,
    so a filter of -1 weights counts the missing positions).  Chain ends are coil.
Filter 5: amphipathic-helix detector (hydrophobic moment at 100 deg), thresholded
    and max-pooled.
Filter 6: amphipathic-strand detector (hydrophobic alternation, 180 deg).
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# P(aa | helix) / P(aa)   (3-state DSSP reduction, H only)
HELIX = dict(A=1.40, C=0.78, D=0.82, E=1.42, F=1.02, G=0.48, H=0.95, I=1.05,
             K=1.16, L=1.30, M=1.32, N=0.76, P=0.42, Q=1.26, R=1.20, S=0.79,
             T=0.80, V=0.90, W=1.04, Y=0.93)
# P(aa | strand) / P(aa)  (E + B)
STRAND = dict(A=0.76, C=1.25, D=0.56, E=0.76, F=1.40, G=0.74, H=1.05, I=1.68,
              K=0.85, L=1.14, M=1.10, N=0.63, P=0.52, Q=0.90, R=0.95, S=0.90,
              T=1.18, V=1.78, W=1.35, Y=1.42)
PRIOR = np.array([0.318, 0.216, 0.466])  # helix, strand, coil (task statement)

# Background amino-acid frequencies (UniProt, %)
FREQ = dict(A=8.25, C=1.37, D=5.45, E=6.75, F=3.86, G=7.07, H=2.27, I=5.96,
            K=5.84, L=9.66, M=2.42, N=4.06, P=4.70, Q=3.93, R=5.53, S=6.56,
            T=5.34, V=6.87, W=1.08, Y=2.92)
# Eisenberg consensus hydrophobicity
HYD = dict(A=0.62, C=0.29, D=-0.90, E=-0.74, F=1.19, G=0.48, H=-0.40, I=1.38,
           K=-1.50, L=1.06, M=0.64, N=-0.78, P=0.12, Q=-0.85, R=-2.53, S=-0.18,
           T=-0.05, V=1.08, W=0.81, Y=0.26)


def _coil_ratios():
    out = {}
    for a in AA:
        r = (1.0 - PRIOR[0] * HELIX[a] - PRIOR[1] * STRAND[a]) / PRIOR[2]
        out[a] = max(r, 0.3)
    return out


COIL = _coil_ratios()


def _vec(table):
    return np.array([table[a] for a in AA], dtype=float)


def _idx(a):
    return AA.index(a)


def _helix_filter():
    half = 8
    w = 2 * half + 1
    lr = np.log(_vec(HELIX))
    W = np.zeros((w, 20))
    for j in range(w):
        d = j - half                      # this row reads residue t + d
        g = np.exp(-abs(d) / 6.0)
        row = g * lr.copy()
        P = _idx("P")
        if d == 0:
            row[P] = -1.0
        elif 1 <= d <= 4:                 # Pro after t: t would be mid-helix
            row[P] = -0.8
        elif -3 <= d <= -1:               # Pro before t: Pro at N1 is allowed
            row[P] = -0.15
        else:
            row[P] = g * lr[P] * 0.6
        if -4 <= d <= -1:                 # N-cap residues and N-terminal acids
            for a in "STND":
                row[_idx(a)] = max(row[_idx(a)], 0.0)
            for a in "DE":
                row[_idx(a)] += 0.08
        if 1 <= d <= 4:                   # basic residues near the C-terminus
            for a in "KRH":
                row[_idx(a)] += 0.06
        W[j] = row
    return W


def _strand_filter():
    half = 6
    w = 2 * half + 1
    lr = np.log(_vec(STRAND))
    W = np.zeros((w, 20))
    for j in range(w):
        d = j - half
        g = np.exp(-abs(d) / 3.0)
        row = g * lr.copy()
        P = _idx("P")
        if d == 0:
            row[P] = -0.75
        W[j] = row
    return W


def _coil_filter():
    half = 7
    w = 2 * half + 1
    lr = np.log(_vec(COIL))
    W = np.zeros((w, 20))
    for j in range(w):
        d = j - half
        g = np.exp(-abs(d) / 3.5)
        row = g * lr.copy()
        if d == 1:                        # residue before a proline is rarely helical
            row[_idx("P")] += 0.25
        W[j] = row
    return W


def _background_stats(h):
    p = _vec(FREQ)
    p = p / p.sum()
    m = float((p * h).sum())
    s = float(np.sqrt((p * (h - m) ** 2).sum()))
    return m, s


def _periodic_filter(period_deg, half, taper, z):
    """Hydrophobic-moment detector: projection of the (centred) hydrophobicity
    profile on cos(period * d), thresholded at z background standard deviations."""
    h = _vec(HYD)
    m, s = _background_stats(h)
    w = 2 * half + 1
    W = np.zeros((w, 20))
    norm2 = 0.0
    for j in range(w):
        d = j - half
        c = np.cos(np.deg2rad(period_deg * d)) * np.exp(-abs(d) / taper)
        W[j] = c * (h - m)
        norm2 += c * c
    sd = s * np.sqrt(norm2)
    W = W / sd                         # output in background-sd units
    return W, -z


def build(features, classes):
    filters = []
    filters.append(dict(weight=_helix_filter(), bias=20.0, pool="none", window=1))
    filters.append(dict(weight=_strand_filter(), bias=20.0, pool="none", window=1))
    filters.append(dict(weight=_coil_filter(), bias=20.0, pool="none", window=1))

    # chain ends: count missing positions
    filters.append(dict(weight=-np.ones((3, 20)), bias=2.5, pool="none", window=1))   # 0.5 at the terminal residue
    filters.append(dict(weight=-np.ones((9, 20)), bias=9.0, pool="none", window=1))   # 4,3,2,1 near the ends

    Wh, bh = _periodic_filter(100.0, 5, 8.0, 1.5)
    filters.append(dict(weight=Wh, bias=bh, pool="max", window=5))
    We, be = _periodic_filter(180.0, 3, 4.0, 1.5)
    filters.append(dict(weight=We, bias=be, pool="max", window=3))

    K = len(filters)
    V = np.zeros((3, K))
    V[0, 0] = 1.0
    V[1, 1] = 1.0
    V[2, 2] = 1.0
    V[2, 3] = 20.0        # terminal residue: always coil in DSSP
    V[2, 4] = 0.3         # graded coil boost near the ends
    V[0, 5] = 0.25        # amphipathic helix
    V[1, 6] = 0.20        # alternating strand
    b = np.log(PRIOR)
    return dict(filters=filters, V=V, b=b)
