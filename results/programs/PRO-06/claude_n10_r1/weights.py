"""Hand-written GOR-like secondary-structure model (no training).

Each class gets a linear "information" filter: for every position j in a window around
residue t, the weight is (positional decay) * (log-odds of the class given the amino acid
at that position).  A large positive bias keeps the relu in its linear range, so the
three filters are just three GOR-style sums.  A few extra non-linear filters add
knowledge the linear sum cannot express (chain ends, amphipathic-helix periodicity,
turn-former and beta-former clusters).  See FINAL.md for the dev history.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# Approximate fraction of residues of each amino acid found in helix (H) and strand (E/B)
# in DSSP-assigned PDB structures (from memory of published statistics).
FH = dict(A=.47, C=.26, D=.27, E=.44, F=.33, G=.16, H=.30, I=.36, K=.39, L=.43,
          M=.43, N=.23, P=.11, Q=.42, R=.40, S=.26, T=.25, V=.29, W=.33, Y=.30)
FE = dict(A=.15, C=.32, D=.11, E=.16, F=.34, G=.14, H=.24, I=.41, K=.18, L=.25,
          M=.25, N=.12, P=.09, Q=.19, R=.21, S=.19, T=.30, V=.42, W=.32, Y=.35)

# Eisenberg consensus hydrophobicity (roughly zero-centred).
HYD = dict(A=.62, C=.29, D=-.90, E=-.74, F=1.19, G=.48, H=-.40, I=1.38, K=-1.50, L=1.06,
           M=.64, N=-.78, P=.12, Q=-.85, R=-2.53, S=-.18, T=-.05, V=1.08, W=.81, Y=.26)

PRIOR = np.array([0.318, 0.216, 0.466])

# Typical amino-acid composition of proteins (percent), used to centre the context term.
_C = dict(A=8.3, C=1.4, D=5.5, E=6.7, F=3.9, G=7.1, H=2.3, I=5.9, K=5.8, L=9.7,
          M=2.4, N=4.1, P=4.7, Q=3.9, R=5.5, S=6.6, T=5.3, V=6.9, W=1.1, Y=2.9)
COMP = np.array([_C[a] for a in "ACDEFGHIKLMNPQRSTVWY"])
COMP = COMP / COMP.sum()

# ---- knobs ---------------------------------------------------------------------
HALF = 8                     # window half-width of the linear filters (w = 17)
DECAY = (5.0, 3.0, 3.5)      # decay length (residues) of positional weights, per class
# total evidence mass per class (sum of positional weights).  DECAY=(7,2.5,3.5) at the
# same masses scored 0.6175 on dev vs 0.6190 for this shape.
MASS = (4.51, 3.70, 3.54)

# AND-like motif clusters (relu threshold makes them fire only on co-occurrence)
TURN = dict(G=1.0, P=1.0, N=0.8, D=0.7, S=0.4)
TURN_WIN, TURN_THR, TURN_W = 4, 1.5, 0.60
BETA = dict(V=1.0, I=1.0, Y=0.8, F=0.8, W=0.7, T=0.6, C=0.6)
BETA_WIN, BETA_THR, BETA_W = 5, 2.4, 0.45
BIG = 40.0                   # bias keeping linear filters positive
OFFSET = (-0.15, 0.28, 0.0)  # decision constants

# periodicity filters
HM_HALF, HM_THR, HM_W = 5, 1.5, 0.08     # helix moment (100 deg), 11 residues
SM_HALF, SM_THR, SM_W = 3, 1.2, 0.0      # strand alternation (180 deg): too noisy, off
GLOB_WIN, GLOB_W = 65, 0.0               # domain-context term: hurt on dev (0.619 -> 0.604), off
CAPS = True                              # position-specific proline / N-cap helix terms


def logodds():
    L = np.zeros((3, 20))
    for i, a in enumerate(AA):
        h, e = FH[a], FE[a]
        c = 1.0 - h - e
        L[0, i] = np.log(h / PRIOR[0])
        L[1, i] = np.log(e / PRIOR[1])
        L[2, i] = np.log(c / PRIOR[2])
    return L


def hyd_vec():
    v = np.array([HYD[a] for a in AA])
    # clip the very polar end so a single R does not dominate
    return np.clip(v, -1.2, 1.4)


def build(features, classes):
    L = logodds()
    w = 2 * HALF + 1
    offs = np.arange(w) - HALF
    filters = []
    for k in range(3):
        prof = np.exp(-np.abs(offs) / DECAY[k])
        W = (MASS[k] / prof.sum()) * prof[:, None] * L[k][None, :]
        if k == 0 and CAPS:
            P = AA.index("P")
            # Pro lacks the NH: allowed only in the first helical turn (N1).
            # After t (offsets +1..+4) it rules out t being inside a helix;
            # just before t (offsets -1..-3) t may be N2..N4, so no penalty.
            for o, v in ((1, -0.9), (2, -0.9), (3, -0.7), (4, -0.5),
                         (-1, 0.0), (-2, -0.05), (-3, -0.1)):
                W[HALF + o, P] = v
            # N-cap residues (S, T, D, N) just before t: t is N1..N3 of a helix.
            for a in "STDN":
                i = AA.index(a)
                for o, v in ((-1, 0.15), (-2, 0.10), (-3, 0.05),
                             (1, -0.10), (2, -0.05)):
                    W[HALF + o, i] += v
        filters.append(dict(weight=W, bias=BIG, pool="none", window=1))

    # Chain-end detector: counts missing residues in a 7-window -> coil near termini.
    filters.append(dict(weight=-np.ones((7, 20)), bias=7.0, pool="none", window=1))

    hv = hyd_vec()
    # Helix hydrophobic moment at 100 deg/residue: four phases, relu, summed by V.
    j = np.arange(2 * HM_HALF + 1) - HM_HALF
    hm_idx = []
    for phi in (0, 90, 180, 270):
        c = np.cos(np.deg2rad(100.0 * j + phi))
        hm_idx.append(len(filters))
        filters.append(dict(weight=c[:, None] * hv[None, :], bias=-HM_THR,
                            pool="none", window=1))
    # Strand alternation at 180 deg/residue: two phases (only if switched on).
    sm_idx = []
    if SM_W != 0:
        j = np.arange(2 * SM_HALF + 1) - SM_HALF
        for s in (1.0, -1.0):
            c = s * np.cos(np.pi * j)
            sm_idx.append(len(filters))
            filters.append(dict(weight=c[:, None] * hv[None, :], bias=-SM_THR,
                                pool="none", window=1))

    # Domain-level context: mean class log-odds over a 65-residue window (if on).
    g_idx = []
    if GLOB_W != 0:
        for k in range(3):
            g_idx.append(len(filters))
            filters.append(dict(weight=L[k][None, :].copy(), bias=BIG, pool="mean",
                                window=GLOB_WIN))

    def motif(table, win, thr):
        W = np.zeros((win, 20))
        for a, v in table.items():
            W[:, AA.index(a)] = v
        return dict(weight=W, bias=-thr, pool="none", window=1)

    t_idx = len(filters)
    filters.append(motif(TURN, TURN_WIN, TURN_THR))
    e_idx = len(filters)
    filters.append(motif(BETA, BETA_WIN, BETA_THR))

    K = len(filters)
    V = np.zeros((3, K))
    b = np.zeros(3)
    for k, gi in enumerate(g_idx):
        V[k, gi] = GLOB_W
        b[k] -= GLOB_W * (BIG + float(COMP @ L[k]))
    for k in range(3):
        V[k, k] = 1.0
        b[k] += np.log(PRIOR[k]) - BIG + OFFSET[k]
    V[2, 3] = 0.5
    V[2, t_idx] += TURN_W
    V[1, e_idx] += BETA_W
    for i in hm_idx:
        V[0, i] += HM_W
        V[1, i] -= 0.5 * HM_W
    for i in sm_idx:
        V[1, i] += SM_W
        V[0, i] -= 0.5 * SM_W
    return dict(filters=filters, V=V, b=b)
