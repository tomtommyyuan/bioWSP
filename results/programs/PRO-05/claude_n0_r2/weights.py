"""Hand-written sorting-signal model for 6 human subcellular compartments.

Every number below is a constant chosen from prior knowledge of protein sorting
signals (Kyte-Doolittle hydropathy, signal peptides, mitochondrial presequences,
ER retention motifs, nuclear localisation signals, C2H2 zinc fingers).
Nothing is fitted.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Kyte-Doolittle hydropathy
KD = {'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8, 'G': -0.4, 'H': -3.2,
      'I': 4.5, 'K': -3.9, 'L': 3.8, 'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5,
      'R': -4.5, 'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3}

L = 1000          # total positions
W2 = 500          # start of the second (C-terminal) window


def vec(d, default=0.0):
    v = np.full(20, default, dtype=float)
    for k, x in d.items():
        for a in k:
            v[IDX[a]] = x
    return v


def hydro_filter(w, thr, start, end, pool):
    """Average KD hydropathy over w residues minus a threshold."""
    row = np.array([KD[a] for a in AA]) / w
    return dict(weight=np.tile(row, (w, 1)), bias=-thr, pool=pool,
                start=start, end=end)


def motif_filter(rows, bias, start, end, pool="max"):
    return dict(weight=np.array(rows, dtype=float), bias=float(bias),
                pool=pool, start=start, end=end)


def build(features, classes):
    F = []      # filters
    names = []

    def add(name, f):
        names.append(name)
        F.append(f)

    # --- N-terminal signals (first window, residues 0..~60) -----------------
    # Signal peptide h-region: 10 very hydrophobic residues starting within 0..25
    add("sp", hydro_filter(10, 2.0, 0, 26, "max"))
    # Long N-terminal hydrophobic stretch (signal anchor of type II proteins,
    # e.g. Golgi glycosyltransferases; also long-h signal peptides)
    add("nanchor", hydro_filter(19, 1.6, 0, 50, "max"))

    # Mitochondrial presequence: R-rich, acid-free amphipathic N-terminus
    # (hydrophobic residues get little credit so that signal peptides, which
    # are also acid-poor, score lower than presequences)
    mts = vec({'R': 1.0, 'K': 0.4, 'H': 0.1, 'A': 0.3, 'S': 0.3, 'L': 0.15,
               'G': 0.1, 'T': 0.15, 'F': 0.1, 'V': 0.05, 'I': 0.0, 'W': 0.0,
               'Y': 0.0, 'M': 0.0, 'C': 0.0, 'Q': 0.0, 'N': -0.1,
               'P': -0.1, 'D': -1.4, 'E': -1.4})
    add("mts", motif_filter([mts] * 30, -3.5, 0, 2, "max"))
    # shorter version (presequence core, residues 1..20)
    add("mts20", motif_filter([mts] * 20, -2.5, 1, 3, "max"))

    # --- Transmembrane helices anywhere past the N-terminus -----------------
    # first window after the signal-peptide region
    add("tm_n", hydro_filter(19, 1.8, 45, W2 - 19 + 1, "max"))
    # second window
    add("tm_c", hydro_filter(19, 1.8, W2, L - 19 + 1, "max"))
    # amount of TM sequence (proxy for number of TM helices)
    add("tm_cnt_n", hydro_filter(19, 1.4, 45, W2 - 19 + 1, "mean"))
    add("tm_cnt_c", hydro_filter(19, 1.4, W2, L - 19 + 1, "mean"))
    # C-terminal hydrophobic segment (tail anchor / GPI signal), ending in last ~45
    add("ctm", hydro_filter(17, 1.6, L - 45, L - 17 + 1, "max"))

    # --- C-terminal retention motifs ----------------------------------------
    # K/H-D-E-L at the very end (ER lumen retention)
    kdel = [vec({'K': 1.0, 'H': 1.0, 'R': 0.6, 'S': 0.3, 'Q': 0.3}),
            vec({'D': 1.0, 'E': 0.4, 'N': 0.3}),
            vec({'E': 1.0, 'D': 0.4, 'Q': 0.3}),
            vec({'L': 1.0, 'F': 0.3, 'I': 0.2, 'M': 0.2})]
    add("kdel", motif_filter(kdel, -2.8, L - 4, L - 4 + 1))
    # di-lysine ER retrieval (KKxx / KxKxx) at the cytosolic C-terminus
    kkxx = [vec({'K': 0.8, 'R': 0.3}),          # -5
            vec({'K': 0.9, 'R': 0.4}),          # -4
            vec({'K': 1.2, 'R': 0.4}),          # -3
            vec({}), vec({})]
    add("kkxx", motif_filter(kkxx, -1.6, L - 5, L - 5 + 1))
    # peroxisomal PTS1 (S/A/C-K/R/H-L) - sends to a compartment outside the 6
    pts1 = [vec({'S': 1.0, 'A': 0.8, 'C': 0.8}),
            vec({'K': 1.0, 'R': 0.8, 'H': 0.6}),
            vec({'L': 1.0, 'M': 0.5})]
    add("pts1", motif_filter(pts1, -2.6, L - 3, L - 3 + 1))

    # --- Nuclear signals ----------------------------------------------------
    # classical monopartite NLS: run of basic residues, P tolerated
    nls_row = vec({'K': 1.0, 'R': 1.0, 'P': 0.2, 'H': 0.3}, default=-0.4)
    add("nls", motif_filter([nls_row] * 6, -4.4, 0, L - 6 + 1))
    # bipartite NLS: KR x10-12 KRKK  (width 16)
    bip = [vec({'K': 1.0, 'R': 1.0})] * 2 + [vec({})] * 10 + \
          [vec({'K': 0.8, 'R': 0.8}, default=-0.2)] * 4
    add("nls_bi", motif_filter(bip, -4.6, 0, L - 16 + 1))
    # basic composition near both ends (K+R fraction)
    kr = vec({'K': 1.0, 'R': 1.0})
    add("kr_n", motif_filter([kr], 0.0, 0, 200, "mean"))
    add("kr_c", motif_filter([kr], 0.0, 800, 1000, "mean"))
    # acidic composition near both ends (D+E): cytosolic proteins are often acidic
    de = vec({'D': 1.0, 'E': 1.0})
    add("de_n", motif_filter([de], 0.0, 0, 200, "mean"))
    add("de_c", motif_filter([de], 0.0, 800, 1000, "mean"))
    # hydrophobic composition (soluble globular vs disordered nuclear)
    hyd = vec({'I': 1.0, 'V': 1.0, 'L': 1.0, 'F': 1.0, 'M': 0.5, 'W': 0.5,
               'C': 0.5, 'Y': 0.5})
    add("hyd_n", motif_filter([hyd], 0.0, 0, 200, "mean"))
    add("hyd_c", motif_filter([hyd], 0.0, 800, 1000, "mean"))
    # S+P+Q+G (low-complexity, transcription-factor-like) composition
    spq = vec({'S': 1.0, 'P': 1.0, 'Q': 1.0, 'G': 0.5})
    add("spq_n", motif_filter([spq], 0.0, 0, 200, "mean"))
    add("spq_c", motif_filter([spq], 0.0, 800, 1000, "mean"))

    # C2H2 zinc finger: C x2 C x3 F x5 L x2 H x3 H
    zf = [vec({}) for _ in range(21)]
    zf[0] = vec({'C': 1.0})
    zf[3] = vec({'C': 1.0})
    zf[7] = vec({'F': 0.5, 'Y': 0.3})
    zf[13] = vec({'L': 0.5, 'I': 0.2})
    zf[16] = vec({'H': 1.0})
    zf[20] = vec({'H': 1.0, 'C': 0.5})
    add("znf", motif_filter(zf, -3.4, 0, L - 21 + 1))
    # zinc finger linker H-T-G-E-K-P (mean pool: counts repeated fingers)
    lk = [vec({'H': 1.0}), vec({'T': 1.0, 'S': 0.5}), vec({'G': 1.0}),
          vec({'E': 1.0, 'Q': 0.4, 'K': 0.4}), vec({'K': 1.0, 'R': 0.8}),
          vec({'P': 1.0})]
    add("tgekp", motif_filter(lk, -4.4, 0, L - 6 + 1, "max"))
    # homeodomain helix 3: W F x N x R (e.g. KIWFQNRRAK)
    hb = [vec({'W': 1.0}), vec({'F': 1.0, 'Y': 0.5}), vec({'Q': 0.4, 'K': 0.2}),
          vec({'N': 1.0}), vec({'R': 0.6, 'K': 0.4}), vec({'R': 1.0, 'K': 0.4})]
    add("homeo", motif_filter(hb, -3.9, 0, L - 6 + 1))
    # RRM RNP1 octamer [RK]-G-[FY]-[GA]-[FY]-[ILV]-x-[FY]
    rnp = [vec({'R': 1.0, 'K': 1.0}), vec({'G': 1.0}), vec({'F': 1.0, 'Y': 1.0}),
           vec({'G': 1.0, 'A': 1.0}), vec({'F': 1.0, 'Y': 1.0}),
           vec({'I': 1.0, 'L': 1.0, 'V': 1.0}), vec({}),
           vec({'F': 1.0, 'Y': 1.0})]
    add("rrm", motif_filter(rnp, -5.6, 0, L - 8 + 1))
    # N-myristoylation: M-G-x-x-x-[STAC] at the very N-terminus
    myr = [vec({'M': 1.0}), vec({'G': 1.5}), vec({}), vec({}), vec({}),
           vec({'S': 0.6, 'T': 0.5, 'A': 0.4, 'C': 0.4, 'G': 0.3})]
    add("myr", motif_filter(myr, -2.6, 0, 1))
    # C-terminal CAAX prenylation box
    caax = [vec({'C': 1.5}),
            vec({'A': 0.4, 'I': 0.5, 'L': 0.5, 'V': 0.5, 'M': 0.4, 'S': 0.2, 'T': 0.2}),
            vec({'A': 0.4, 'I': 0.5, 'L': 0.5, 'V': 0.5, 'M': 0.4, 'S': 0.2, 'T': 0.2}),
            vec({'S': 0.3, 'M': 0.3, 'L': 0.3, 'Q': 0.2, 'A': 0.2, 'F': 0.2})]
    add("caax", motif_filter(caax, -2.2, L - 4, L - 4 + 1))

    # --- read-out -----------------------------------------------------------
    K = len(F)
    col = {n: i for i, n in enumerate(names)}
    V = np.zeros((6, K))
    b = np.zeros(6)

    def setw(c, d):
        for n, x in d.items():
            V[c, col[n]] = x

    # typical feature scales: sp 0..1.5, nanchor 0..1.5, mts 0..5, mts20 0..4,
    # tm_* 0..1.5, tm_cnt_* 0..0.15, ctm 0..1.5, kdel/kkxx/pts1 0..1.2,
    # nls 0..1.6, nls_bi 0..1.8, compositions are fractions (~0.1-0.3),
    # znf 0..1.6, tgekp 0..1.6
    # Cytoplasm: default destination of proteins without sorting signals
    setw(0, {"sp": -2.0, "nanchor": -1.0, "mts": -0.25, "mts20": -0.2,
             "tm_n": -1.2, "tm_c": -1.2, "tm_cnt_n": -6.0, "tm_cnt_c": -6.0,
             "ctm": -0.6, "kdel": -2.0, "kkxx": -0.5,
             "nls": -0.3, "nls_bi": -0.2, "znf": -1.0, "tgekp": -0.8,
             "homeo": -0.8, "rrm": 0.2, "myr": 0.2,
             "kr_n": -3.0, "kr_c": -3.0, "de_n": 2.0, "de_c": 2.0,
             "hyd_n": 1.5, "hyd_c": 1.5, "spq_n": -1.0, "spq_c": -1.0})
    b[0] = 0.0
    # Nucleus
    setw(1, {"sp": -2.0, "nanchor": -1.0, "mts": -0.3, "mts20": -0.25,
             "tm_n": -1.2, "tm_c": -1.2, "tm_cnt_n": -6.0, "tm_cnt_c": -6.0,
             "ctm": -0.6, "kdel": -2.0, "kkxx": -0.3, "pts1": -0.5,
             "nls": 1.2, "nls_bi": 0.8, "znf": 2.0, "tgekp": 2.0,
             "homeo": 2.0, "rrm": 0.8, "myr": -0.5, "caax": -0.5,
             "kr_n": 10.0, "kr_c": 10.0, "de_n": 2.0, "de_c": 2.0,
             "hyd_n": -9.0, "hyd_c": -9.0, "spq_n": 4.0, "spq_c": 4.0})
    b[1] = -2.0
    # Cell membrane
    setw(2, {"sp": 0.8, "nanchor": 0.5, "mts": -0.1, "mts20": -0.1,
             "tm_n": 2.0, "tm_c": 2.2, "tm_cnt_n": 12.0, "tm_cnt_c": 12.0,
             "ctm": 0.8, "kdel": -2.0, "kkxx": -0.8, "pts1": -0.3,
             "nls": -0.2, "znf": -1.0, "tgekp": -1.0, "homeo": -1.0,
             "myr": 1.2, "caax": 1.5,
             "kr_n": 1.0, "kr_c": 1.0, "hyd_n": 1.0, "hyd_c": 1.0})
    b[2] = -2.2
    # Endoplasmic reticulum
    setw(3, {"sp": 1.5, "nanchor": 1.0, "mts": -0.1, "mts20": -0.1,
             "tm_n": 1.2, "tm_c": 1.2, "tm_cnt_n": 3.0, "tm_cnt_c": 3.0,
             "ctm": 1.4, "kdel": 4.0, "kkxx": 2.0, "pts1": -0.3,
             "nls": -0.3, "znf": -1.0, "tgekp": -1.0,
             "hyd_n": 2.0, "hyd_c": 2.0, "spq_n": -1.0, "spq_c": -1.0})
    b[3] = -3.0
    # Mitochondrion
    setw(4, {"sp": -2.0, "nanchor": -1.0, "mts": 0.6, "mts20": 0.6,
             "tm_n": -0.2, "tm_c": -0.3, "tm_cnt_n": -3.0, "tm_cnt_c": -3.0,
             "ctm": 0.2, "kdel": -2.0, "kkxx": -0.5, "pts1": -0.5,
             "nls": -0.4, "nls_bi": -0.3, "znf": -1.5, "tgekp": -1.5,
             "de_n": -3.0, "spq_n": -2.0, "spq_c": -2.0,
             "hyd_n": 1.5, "hyd_c": 1.0})
    b[4] = -2.5
    # Golgi apparatus
    setw(5, {"sp": 0.8, "nanchor": 1.6, "mts": -0.1, "mts20": -0.1,
             "tm_n": 0.6, "tm_c": 0.5, "tm_cnt_n": -8.0, "tm_cnt_c": -8.0,
             "ctm": 0.5, "kdel": -1.0, "kkxx": 0.3, "pts1": -0.3,
             "nls": -0.3, "znf": -1.0, "tgekp": -1.0, "homeo": -1.0,
             "myr": 0.8, "caax": 0.3,
             "kr_n": 0.5, "hyd_n": 0.5})
    b[5] = -3.2

    filters = []
    for f in F:
        filters.append(dict(weight=np.asarray(f["weight"], dtype=float),
                            bias=float(f["bias"]), pool=f["pool"],
                            start=int(f["start"]), end=int(f["end"])))
    global FEATURE_NAMES
    FEATURE_NAMES = names
    return dict(filters=filters, V=V, b=b)
