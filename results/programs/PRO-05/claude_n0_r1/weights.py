"""Hand-written weights for a 6-compartment human protein localisation model.

Nothing here is trained. Every filter encodes a known sorting signal or a known
composition bias, and the output matrix V gives each feature a sign and size
chosen from what is known about protein sorting. See FINAL.md.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Approximate background amino-acid frequencies of the human proteome.
BG = {"A": .070, "C": .023, "D": .047, "E": .071, "F": .036, "G": .066, "H": .026,
      "I": .043, "K": .057, "L": .099, "M": .021, "N": .036, "P": .063, "Q": .048,
      "R": .056, "S": .083, "T": .053, "V": .060, "W": .012, "Y": .027}

# Hydrophobic "membrane-helix" score per residue (roughly a capped,
# rescaled Kyte-Doolittle scale: strong apolar residues ~1, charges strongly
# negative, helix-breaking proline negative).
HYD = {"L": 1.0, "I": 1.0, "V": 1.0, "F": 1.0, "M": 0.8, "C": 0.6, "A": 0.5,
       "W": 0.5, "Y": 0.2, "G": 0.1, "T": 0.1, "S": 0.0, "P": -0.5,
       "N": -0.8, "Q": -0.8, "H": -0.8, "D": -1.5, "E": -1.5, "K": -1.5, "R": -1.5}

L_SEQ = 1000


def _row(d, default=0.0):
    r = np.full(20, default, dtype=float)
    for a, v in d.items():
        r[IDX[a]] = v
    return r


def _uniform(width, d, scale=1.0):
    """Filter with the same per-residue weights at every position."""
    return np.tile(_row(d) * scale, (width, 1))


def _motif(width, spec):
    """spec: {offset: {aa: weight}}; all other entries 0."""
    w = np.zeros((width, 20))
    for off, d in spec.items():
        w[off] += _row(d)
    return w


def _filt(weight, bias, pool, start=None, end=None):
    w = np.asarray(weight, dtype=float)
    f = {"weight": w, "bias": float(bias), "pool": pool}
    width = w.shape[0]
    f["start"] = 0 if start is None else int(start)
    f["end"] = (L_SEQ - width + 1) if end is None else int(end)
    return f


def _features():
    """Returns a list of (name, filter)."""
    F = []

    # --- secretory pathway / membrane signals -------------------------------
    # N-terminal signal peptide h-region: 12 residues, ~9 strongly apolar,
    # starting within the first ~22 residues.
    F.append(("sp", _filt(_uniform(12, HYD, 0.5), -6.5 * 0.5, "max", 1, 22)))
    # Transmembrane helix anywhere (17-residue apolar window).
    tm_w = _uniform(17, HYD, 0.4)
    F.append(("tm_max", _filt(tm_w, -10 * 0.4, "max")))
    # Amount of membrane helix (multi-pass proteins): mean of the same filter.
    F.append(("tm_mean", _filt(tm_w, -10 * 0.4, "mean")))
    # N-terminal signal anchor (type II membrane proteins, e.g. Golgi enzymes,
    # P450s): a full-length TM helix starting in the first ~45 residues.
    F.append(("tm_nterm", _filt(tm_w, -10 * 0.4, "max", 0, 45)))
    # C-terminal tail anchor: TM helix in the last ~37 residues.
    F.append(("tm_cterm", _filt(tm_w, -10 * 0.4, "max", 963, 984)))

    # --- mitochondrial presequence ------------------------------------------
    mts = {"R": .6, "K": .35, "H": .1, "L": .3, "A": .25, "S": .2, "F": .2,
           "W": .2, "I": .1, "V": .1, "M": .1, "Y": .1, "T": .1, "G": 0.0,
           "Q": 0.0, "C": 0.0, "N": -.1, "P": -.1, "D": -1.5, "E": -1.5}
    F.append(("mts", _filt(_uniform(25, mts, 1 / 1.5), -4.0 / 1.5, "max", 0, 3)))

    # --- ER retention ---------------------------------------------------------
    # C-terminal (K/H/R)DEL, exactly at the last four residues.
    kdel = _motif(4, {0: {"K": 2, "H": 2, "R": 1.5, "S": 0.5},
                      1: {"D": 2, "E": 1},
                      2: {"E": 2, "D": 0.5},
                      3: {"L": 2, "F": 0.5}})
    F.append(("kdel", _filt(kdel / 1.5, -6.5 / 1.5, "max", 996, 997)))
    # C-terminal di-lysine KKXX / KXKXX.
    kkxx = _motif(5, {0: {"K": 1.0}, 1: {"K": 1.2, "R": 0.6}, 2: {"K": 1.5, "R": 0.8}})
    F.append(("kkxx", _filt(kkxx, -2.2, "max", 995, 996)))

    # --- nuclear signals --------------------------------------------------------
    # Monopartite NLS: >=4-5 basic residues in 6.
    nls = _uniform(6, {"K": 1, "R": 1, "H": .2, "P": .2, "D": -1, "E": -1})
    F.append(("nls", _filt(nls, -4.0, "max")))
    # Bipartite NLS: KR x10 KKxK-like.
    bip = _motif(16, {0: {"K": 1, "R": 1}, 1: {"K": 1, "R": 1},
                      11: {"K": .6, "R": .6}, 12: {"K": .6, "R": .6},
                      13: {"K": .6, "R": .6}, 14: {"K": .6, "R": .6},
                      15: {"K": .6, "R": .6}})
    F.append(("bipnls", _filt(bip, -4.4, "max")))
    # C2H2 zinc finger: C x2 C x3 F x5 L x2 H x3 H.
    zf = _motif(23, {0: {"C": 1.5}, 3: {"C": 1.5}, 5: {"C": 0.4},
                     7: {"F": .8, "Y": .5}, 13: {"L": .8, "I": .3, "V": .3, "M": .3},
                     16: {"H": 1.5}, 20: {"H": 1.5}, 21: {"H": 0.6}})
    F.append(("zf", _filt(zf / 2, -5.5 / 2, "max")))
    # Homeodomain helix 3: WFxNxR.
    hd = _motif(6, {0: {"W": 1.5}, 1: {"F": 1.5, "Y": 0.5}, 2: {"Q": .5},
                    3: {"N": 1.5}, 4: {"R": .5, "K": .3}, 5: {"R": 1.5}})
    F.append(("homeo", _filt(hd / 2, -5.0 / 2, "max")))
    # Basic leucine zipper / bHLH-like: L x6 L x6 L x6 L.
    lz = _motif(29, {0: {"L": 1}, 7: {"L": 1}, 14: {"L": 1}, 21: {"L": 1}, 28: {"L": 1}})
    F.append(("lzip", _filt(lz, -4.0, "max")))

    # --- lipid anchors / C-terminal membrane motifs ---------------------------
    caax = _motif(4, {0: {"C": 2.0},
                      1: {"A": .5, "V": .5, "I": .5, "L": .5, "M": .3, "T": .3, "S": .2},
                      2: {"A": .5, "V": .5, "I": .5, "L": .5, "M": .3, "F": .3},
                      3: {"S": .4, "M": .4, "Q": .4, "A": .4, "L": .4, "C": .3, "T": .2}})
    F.append(("caax", _filt(caax, -2.5, "max", 996, 997)))
    pdz = _motif(4, {1: {"S": 1, "T": 1}, 3: {"V": 1, "I": .8, "L": .8}})
    F.append(("pdz", _filt(pdz, -1.5, "max", 996, 997)))
    myr = _motif(6, {0: {"M": 1}, 1: {"G": 2}, 2: {"P": -1}, 5: {"S": 1, "T": .7}})
    F.append(("myr", _filt(myr, -3.5, "max", 0, 1)))
    # Peroxisomal PTS1 (S/A/C)(K/R/H)L at the C-terminus -> none of the six.
    pts1 = _motif(3, {0: {"S": 1, "A": .8, "C": .8}, 1: {"K": 1, "R": .8, "H": .6},
                      2: {"L": 1, "M": .4}})
    F.append(("pts1", _filt(pts1, -2.4, "max", 997, 998)))

    # --- composition: one mean-pooled width-1 filter per amino acid ----------
    for a in AA:
        F.append(("comp_" + a, _filt(_uniform(1, {a: 1.0}), 0.0, "mean")))
    return F


CLASSES = ["Cytoplasm", "Nucleus", "Cell membrane", "Endoplasmic reticulum",
           "Mitochondrion", "Golgi apparatus"]

# Signal-feature weights per class:
#            Cyto   Nuc   Mem    ER   Mito  Golgi
SIG_V = {
    "sp":       [-1.5, -1.5,  0.5,  1.0, -1.5,  0.6],
    "tm_max":   [-1.0, -1.0,  1.2,  0.9,  0.0,  0.8],
    "tm_mean":  [-3.0, -3.0,  9.0,  3.0, -3.0,  1.0],
    "tm_nterm": [-0.3, -0.3,  0.1,  0.6,  0.3,  1.4],
    "tm_cterm": [-0.3, -0.3, -0.2,  1.0,  0.5,  0.5],
    "mts":      [-0.8, -0.8, -0.5, -0.3,  3.0, -0.3],
    "kdel":     [-0.5, -0.5, -0.3,  3.0,  0.0,  0.4],
    "kkxx":     [ 0.0,  0.0,  0.0,  0.6,  0.0,  0.2],
    "nls":      [-0.3,  1.0, -0.3, -0.3, -0.2, -0.3],
    "bipnls":   [-0.2,  0.6, -0.2, -0.2, -0.1, -0.2],
    "zf":       [-0.8,  2.0, -0.5, -0.5, -0.5, -0.5],
    "homeo":    [-0.8,  2.0, -0.5, -0.5, -0.5, -0.5],
    "lzip":     [-0.1,  0.3, -0.1, -0.1, -0.1,  0.0],
    "caax":     [ 0.3,  0.0,  1.0,  0.0,  0.0,  0.3],
    "pdz":      [ 0.0,  0.0,  0.4,  0.0,  0.0,  0.0],
    "myr":      [ 0.2, -0.2,  0.6,  0.0,  0.2,  0.4],
    "pts1":     [-0.2, -0.2, -0.2, -0.2, -0.3, -0.2],
}

# Composition preferences (log-ratio-like, before centring), per class.
#          A     C     D     E     F     G     H     I     K     L     M     N     P     Q     R     S     T     V     W     Y
COMP = {
    "Cytoplasm":
        [ .3,   0,   .3,   .4,   0,   .2,   .1,   .1,   .2,   .1,   0,    0,    0,    0,  -.1,  -.3,   0,   .2,  -.2,   0],
    "Nucleus":
        [-.2,  -.6,   0,   .3,  -.5,   0,   .2,  -.4,   .7,  -.3,  -.1,   .1,   .4,   .5,   .7,   .6,   .1,  -.5,  -.5,  -.3],
    "Cell membrane":
        [ 0,    .4,  -.4,  -.5,   .6,   .2,   0,    .5,  -.4,   .5,   .2,   0,   -.1,  -.3,  -.1,   .1,   .2,   .5,   .5,   .3],
    "Endoplasmic reticulum":
        [ .1,   .1,  -.1,   0,    .4,   .1,   0,    .3,  -.1,   .5,   .1,   0,   -.1,  -.1,  -.1,  -.1,   0,   .3,   .3,   .2],
    "Mitochondrion":
        [ .4,  -.1,   0,   -.1,  -.1,   .3,   .1,   0,    .1,   .2,   .1,  -.2,  -.2,  -.2,   .4,  -.3,   .1,   .2,  -.1,   0],
    "Golgi apparatus":
        [ 0,    .2,   0,    .1,   .1,   0,    .1,   0,   -.1,   .3,   0,    .1,   0,    .2,   .1,   .1,   0,    0,    .3,   .3],
}
COMP_SCALE = 25.0

# Output offsets: roughly the log-odds of each compartment's base rate.
B = [-0.3, -0.6, -1.4, -2.2, -2.2, -2.7]


def build(features, classes):
    names_filters = _features()
    names = [n for n, _ in names_filters]
    filters = [f for _, f in names_filters]
    cls = list(classes) if classes is not None else CLASSES
    order = [CLASSES.index(c) for c in cls]

    bg = np.array([BG[a] for a in AA])
    bg = bg / bg.sum()

    K = len(filters)
    V = np.zeros((len(cls), K))
    for ci, c in enumerate(order):
        for k, n in enumerate(names):
            if n in SIG_V:
                V[ci, k] = SIG_V[n][c]
        comp = np.array(COMP[CLASSES[c]], dtype=float)
        comp = comp - float(comp @ bg)  # zero contribution for a background protein
        for ai, a in enumerate(AA):
            V[ci, names.index("comp_" + a)] = COMP_SCALE * comp[ai]
    b = np.array([B[c] for c in order], dtype=float)
    return {"filters": filters, "V": V, "b": b}
