"""Hand-written GOR-like convolutional model of 3-state secondary structure.

Every number below is a constant written from textbook knowledge of amino-acid
conformational preferences (Chou-Fasman style propensities from PDB/DSSP surveys,
the Eisenberg consensus hydrophobicity scale, UniProt background frequencies).
Nothing is fitted.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# Background amino-acid frequencies (UniProt, %).
BG = dict(A=8.25, R=5.53, N=4.06, D=5.45, C=1.37, Q=3.93, E=6.75, G=7.07, H=2.27,
          I=5.96, L=9.66, K=5.84, M=2.42, F=3.86, P=4.70, S=6.56, T=5.34, W=1.08,
          Y=2.92, V=6.87)

# Propensity = P(aa | state) / P(aa), approximate PDB/DSSP survey values.
P_HELIX = dict(A=1.41, R=1.21, N=0.76, D=0.99, C=0.66, Q=1.27, E=1.39, G=0.43, H=0.87,
               I=1.04, L=1.30, K=1.17, M=1.32, F=1.00, P=0.34, S=0.79, T=0.76, W=1.02,
               Y=0.95, V=0.90)
P_STRAND = dict(A=0.72, R=0.98, N=0.65, D=0.55, C=1.33, Q=0.90, E=0.75, G=0.75, H=0.99,
                I=1.71, L=1.15, K=0.85, M=1.12, F=1.42, P=0.40, S=0.92, T=1.24, W=1.36,
                Y=1.47, V=1.86)
P_COIL = dict(A=0.83, R=0.88, N=1.37, D=1.25, C=0.97, Q=0.90, E=0.88, G=1.50, H=1.08,
              I=0.67, L=0.75, K=0.98, M=0.80, F=0.79, P=1.65, S=1.17, T=1.03, W=0.82,
              Y=0.85, V=0.68)

# Eisenberg consensus hydrophobicity (mean ~0).
HYD = dict(A=0.62, R=-2.53, N=-0.78, D=-0.90, C=0.29, Q=-0.85, E=-0.74, G=0.48, H=-0.40,
           I=1.38, L=1.06, K=-1.50, M=0.64, F=1.19, P=0.12, S=-0.18, T=-0.05, W=0.81,
           Y=0.26, V=1.08)

# ---- hand-set hyper-parameters -------------------------------------------------
H_HALF, H_SIGMA = 8, 3.5       # helix evidence window (+-8), Gaussian taper
E_HALF, E_SIGMA = 4, 1.7       # strand
C_HALF, C_SIGMA = 4, 1.7       # coil
EDGE_HALF = 6                  # chain-end detector
HM_HALF, HM_SIGMA = 5, 3.5     # helical hydrophobic moment (100 deg)
SM_HALF, SM_SIGMA = 3, 2.0     # strand alternation (180 deg)

PRIOR = dict(helix=0.318, strand=0.216, coil=0.466)
# hand-set class offsets (log units) and feature gains
OFFSET = dict(helix=0.0, strand=0.3, coil=0.0)
EDGE_COIL = 0.35               # per missing residue in the edge window
HM_GAIN = 0.50                 # per (random-sequence) std of helical moment
SM_GAIN = 0.40              # per std of strand alternation
COMP_GAIN, COMP_WINDOW = 0.0, 65  # composition context (helix vs strand)
HELIX_ASYM = False
# neighbour vote: mean over a window of relu(linear margin of class k over the others)
VOTE_GAIN = dict(helix=0.0, strand=0.0, coil=0.0)
VOTE_WINDOW = dict(helix=7, strand=5, coil=5)
BIG = 30.0                   # bias making a filter linear (relu never clips)


def _vec(d):
    return np.array([d[a] for a in AA], dtype=float)


def _bgvec():
    v = _vec(BG)
    return v / v.sum()


def _gauss(half, sigma):
    j = np.arange(-half, half + 1, dtype=float)
    return j, np.exp(-j ** 2 / (2 * sigma ** 2))


def _logodds_filter(prop, half, sigma, extra=None):
    bg = _bgvec()
    lo = np.log(_vec(prop))
    lo = lo - (bg * lo).sum()          # zero expectation under background
    j, g = _gauss(half, sigma)
    W = g[:, None] * lo[None, :]
    if extra is not None:
        W = W + extra(j)
    return W


def _helix_extra(j):
    """Proline: no amide H, so it cannot sit inside a helix past its first turn.
    Pro just before t (could be the N1 residue of a helix containing t) is
    tolerated; Pro at t or in the following turn is penalised more."""
    E = np.zeros((len(j), 20))
    p = AA.index("P")
    for i, off in enumerate(j):
        if -3 <= off <= -1:
            E[i, p] += 0.5
        elif 0 <= off <= 4:
            E[i, p] -= 0.4
    # helix dipole and capping: acidic residues and N-cap residues (S, T, D, N)
    # sit at the N-terminal end of helices (before t, off < 0), basic residues at
    # the C-terminal end (after t, off > 0).
    asym = dict(D=(0.20, -0.20), E=(0.10, -0.10), S=(0.12, -0.08), T=(0.12, -0.08),
                N=(0.12, -0.08), K=(-0.12, 0.12), R=(-0.12, 0.12), H=(-0.08, 0.08))
    if HELIX_ASYM:
        for aa, (before, after) in asym.items():
            k = AA.index(aa)
            for i, off in enumerate(j):
                if -4 <= off <= -1:
                    E[i, k] += before
                elif 1 <= off <= 4:
                    E[i, k] += after
    return E


def _moment_filters(half, sigma, angle_deg, phases_deg):
    bg = _bgvec()
    h = _vec(HYD)
    h = h - (bg * h).sum()
    var_h = (bg * h ** 2).sum()
    j, g = _gauss(half, sigma)
    out = []
    for ph in phases_deg:
        c = np.cos(np.deg2rad(angle_deg * j + ph)) * g
        W = c[:, None] * h[None, :]
        std = np.sqrt((c ** 2).sum() * var_h)
        W = W / std
        out.append(W)
        out.append(-W)
    return out


def build(features, classes):
    filters = []
    rows = []   # (helix, strand, coil) weight of each filter

    def add(W, bias, pool="none", window=1, v=(0.0, 0.0, 0.0)):
        filters.append(dict(weight=np.asarray(W, dtype=float), bias=float(bias),
                            pool=pool, window=int(window)))
        rows.append(v)

    const = np.zeros(3)

    # 1-3: GOR-like linear evidence (relu kept linear by a large bias)
    lin = [_logodds_filter(P_HELIX, H_HALF, H_SIGMA, _helix_extra),
           _logodds_filter(P_STRAND, E_HALF, E_SIGMA),
           _logodds_filter(P_COIL, C_HALF, C_SIGMA)]
    for k, W in enumerate(lin):
        add(W, BIG, v=tuple(1.0 if i == k else 0.0 for i in range(3)))
    const -= BIG

    names = ("helix", "strand", "coil")
    base = np.array([np.log(PRIOR[c]) + OFFSET[c] for c in names])
    half = max(W.shape[0] for W in lin) // 2
    pad = [np.pad(W, ((half - W.shape[0] // 2,) * 2, (0, 0))) for W in lin]
    for k, name in enumerate(names):
        g = VOTE_GAIN[name]
        if g == 0.0:
            continue
        others = [i for i in range(3) if i != k]
        Wm = pad[k] - 0.5 * (pad[others[0]] + pad[others[1]])
        bm = base[k] - 0.5 * (base[others[0]] + base[others[1]])
        add(Wm, bm, pool="mean", window=VOTE_WINDOW[name],
            v=tuple(g if i == k else 0.0 for i in range(3)))

    # 4: chain-end detector = number of absent positions in the window
    w = 2 * EDGE_HALF + 1
    add(-np.ones((w, 20)), float(w), v=(0, 0, EDGE_COIL))

    # helical amphipathic moment ~ |sum h cos(100 j + phi)| (3 phases, +/-)
    hm = _moment_filters(HM_HALF, HM_SIGMA, 100.0, [0.0, 60.0, 120.0])
    # E|x| for a unit normal = 0.798; sum over 3 phases ~ 1.87*|M| -> scale
    for W in hm:
        add(W, 0.0, v=(HM_GAIN / 1.87, 0, 0))
    const[0] -= HM_GAIN * np.sqrt(np.pi / 2)   # random-sequence mean of |M| (Rayleigh)
    # strand alternation |sum h (-1)^j|
    sm = _moment_filters(SM_HALF, SM_SIGMA, 180.0, [0.0])
    for W in sm:
        add(W, 0.0, v=(0, SM_GAIN, 0))
    const[1] -= SM_GAIN * 0.798

    # domain-level composition: mean of (helix - strand) log-odds over +-32 residues
    # (amino-acid composition is a known predictor of all-alpha vs all-beta class)
    if COMP_GAIN != 0.0:
        bg = _bgvec()
        lh = np.log(_vec(P_HELIX)); lh -= (bg * lh).sum()
        le = np.log(_vec(P_STRAND)); le -= (bg * le).sum()
        add((lh - le)[None, :], BIG, pool="mean", window=COMP_WINDOW,
            v=(COMP_GAIN, -COMP_GAIN, 0.0))
        const[0] -= COMP_GAIN * BIG
        const[1] += COMP_GAIN * BIG

    V = np.array(rows, dtype=float).T
    b = np.array([np.log(PRIOR[c]) + OFFSET[c] for c in ("helix", "strand", "coil")]) + const
    return dict(filters=filters, V=V, b=b)
