"""Hand-written sorting-signal model for 6 human subcellular compartments.

Every number below is a constant chosen from knowledge of protein sorting signals
(signal peptides, transmembrane helices, mitochondrial presequences, NLS, C2H2 zinc
fingers, ER-retrieval motifs, lipidation motifs, composition biases). Nothing is fitted.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Kyte-Doolittle hydropathy
KD = {'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8, 'G': -0.4, 'H': -3.2,
      'I': 4.5, 'K': -3.9, 'L': 3.8, 'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5,
      'R': -4.5, 'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3}

# Nuclear-vs-cytoplasmic composition bias (positive = typical of nuclear proteins:
# basic, Ser/Pro/Gln-rich, disordered; negative = hydrophobic/globular/Cys)
NUC = {'A': -0.2, 'C': -0.6, 'D': -0.1, 'E': 0.1, 'F': -0.6, 'G': 0.0, 'H': 0.2,
       'I': -0.5, 'K': 0.7, 'L': -0.3, 'M': -0.1, 'N': 0.1, 'P': 0.4, 'Q': 0.5,
       'R': 0.7, 'S': 0.6, 'T': 0.0, 'V': -0.5, 'W': -0.5, 'Y': -0.3}

# Mitochondrial presequence propensity: Arg-rich, amphipathic (Leu/Ala/Ser), no acidic residues
MTS = {'A': 0.3, 'C': 0.05, 'D': -1.5, 'E': -1.5, 'F': 0.2, 'G': -0.15, 'H': 0.1,
       'I': 0.15, 'K': 0.15, 'L': 0.3, 'M': 0.1, 'N': -0.2, 'P': -0.3, 'Q': 0.05,
       'R': 1.2, 'S': 0.3, 'T': 0.15, 'V': 0.05, 'W': 0.15, 'Y': 0.1}

L = 1000
HALF = 500


def vec(d, default=0.0):
    v = np.full(20, default, dtype=float)
    for a, x in d.items():
        v[IDX[a]] = x
    return v


def pos_motif(width, spec, default=0.0):
    """spec: {position: {aa: weight}}"""
    w = np.full((width, 20), default, dtype=float)
    for p, d in spec.items():
        for a, x in d.items():
            w[p, IDX[a]] = x
    return w


def build(features, classes):
    filters = []
    names = []

    def add(name, weight, bias, pool, start=None, end=None):
        weight = np.asarray(weight, dtype=float)
        if weight.ndim == 1:
            weight = weight[None, :]
        w = weight.shape[0]
        f = {"weight": weight, "bias": float(bias), "pool": pool,
             "start": 0 if start is None else int(start),
             "end": (L - w + 1) if end is None else int(end)}
        filters.append(f)
        names.append(name)

    kd = vec(KD)

    # 0 presence (fraction of filled positions) -- used to remove offsets below
    add("pres", np.ones(20), 0.0, "mean")
    # 1 nuclear composition (offset 3 keeps relu linear)
    add("nuc_comp", 3.0 + vec(NUC), 0.0, "mean")
    # 2 mean hydropathy (offset 5)
    add("kd_mean", 5.0 + kd, 0.0, "mean")
    # 3 cysteine fraction
    add("cys", vec({'C': 1.0}), 0.0, "mean")
    # 4 signal peptide h-region: 12-residue hydrophobic core within first ~33 residues
    add("sp", np.tile(kd / 6.0, (12, 1)), -18.0 / 6.0, "max", 0, 22)
    # 5 N-terminal signal anchor (type II TM, Golgi/ER enzymes): 20-res TM starting at 4..49
    add("anchor", np.tile(kd / 10.0, (20, 1)), -32.0 / 10.0, "max", 4, 50)
    # 6 any internal TM helix (not at the very N-terminus); high threshold to skip signal peptides
    add("tm_max", np.tile(kd / 10.0, (20, 1)), -34.0 / 10.0, "max", 60, L - 20 + 1)
    # 7 amount of TM helix (multi-pass proteins)
    add("tm_mean", np.tile(kd / 10.0, (20, 1)), -34.0 / 10.0, "mean", 0, L - 20 + 1)
    # 8 long TM helix (plasma-membrane TMDs are longer than ER/Golgi ones)
    add("tm_long", np.tile(kd / 10.0, (26, 1)), -42.0 / 10.0, "max", 0, L - 26 + 1)
    # 9 mitochondrial presequence
    add("mts", np.tile(vec(MTS), (20, 1)), -3.5, "max", 1, 5)
    # 10 KDEL-type ER retention at the C-terminus (last 4 residues)
    add("kdel", pos_motif(4, {0: {'K': 1.0, 'H': 0.8, 'R': 0.7, 'Q': 0.3},
                              1: {'D': 1.0, 'E': 0.6, 'N': 0.3},
                              2: {'E': 1.0, 'D': 0.3},
                              3: {'L': 1.2, 'F': 0.3, 'M': 0.3}}), -2.4, "max", 996, 997)
    # 11 di-lysine ER retrieval KKxx / KxKxx (last 5 residues)
    add("kkxx", pos_motif(5, {0: {'K': 0.8, 'R': 0.3}, 1: {'K': 0.8, 'R': 0.3},
                              2: {'K': 1.0, 'R': 0.4}}), -1.5, "max", 995, 996)
    # 12 monopartite NLS (K/R cluster)
    nls = vec({'K': 1.0, 'R': 1.0, 'P': 0.2, 'H': 0.2, 'D': -1.5, 'E': -1.5}, -0.5)
    add("nls", np.tile(nls, (6, 1)), -4.0, "max")
    # 13 bipartite / extended basic region
    bip = vec({'K': 1.0, 'R': 1.0, 'D': -1.0, 'E': -1.0}, -0.1)
    add("nls_bip", np.tile(bip, (18, 1)), -8.0, "max")
    # 14/15 C2H2 zinc finger  C-x2-C-x3-F-x5-L-x2-H-x3-H (count and presence)
    zf = pos_motif(23, {0: {'C': 1.5}, 2: {'C': 0.4}, 3: {'C': 1.5}, 4: {'C': 0.3},
                        7: {'F': 0.8, 'Y': 0.5}, 13: {'L': 0.8, 'I': 0.3, 'V': 0.3},
                        16: {'H': 1.5}, 19: {'H': 0.3}, 20: {'H': 1.5}, 21: {'H': 0.3},
                        22: {'T': 0.2}})
    add("zf_max", zf, -4.5, "max")
    add("zf_mean", zf, -4.5, "mean")
    # 16 C-terminal hydrophobic tail (tail anchor / GPI signal), TM within last ~40 residues
    add("cterm_tm", np.tile(kd / 10.0, (18, 1)), -28.0 / 10.0, "max", 955, L - 18 + 1)
    # 17 PDZ-binding C-terminus (S/T-x-V/L/I-COOH)
    add("pdz", pos_motif(3, {0: {'S': 0.8, 'T': 0.8}, 2: {'V': 1.0, 'L': 0.7, 'I': 0.7}}),
        -1.5, "max", 997, 998)
    # 18 peroxisomal PTS1 (S/A/C-K/R/H-L/M-COOH) -> mostly none of the 6
    add("pts1", pos_motif(3, {0: {'S': 1.0, 'A': 0.8, 'C': 0.6},
                              1: {'K': 1.0, 'R': 0.9, 'H': 0.6},
                              2: {'L': 1.0, 'M': 0.6}}), -2.5, "max", 997, 998)
    # 19 RS / SR-rich splicing-factor domain
    rs = vec({'R': 1.0, 'S': 1.0, 'D': 0.2, 'E': 0.2}, -0.6)
    add("rs", np.tile(rs, (12, 1)), -8.5, "max")
    # 20 N-myristoylation M-G-x-x-x-S/T
    add("myr", pos_motif(6, {0: {'M': 0.5}, 1: {'G': 1.5}, 5: {'S': 0.6, 'T': 0.5, 'A': 0.2,
                                                               'C': 0.3, 'G': 0.2}}),
        -2.0, "max", 0, 1)
    # 21 CAAX prenylation box (C-a-a-X-COOH)
    add("caax", pos_motif(4, {0: {'C': 1.5}, 1: {'V': 0.3, 'I': 0.3, 'L': 0.3, 'A': 0.2},
                              2: {'V': 0.3, 'I': 0.3, 'L': 0.3, 'A': 0.2},
                              3: {'S': 0.2, 'M': 0.2, 'L': 0.2, 'Q': 0.2, 'A': 0.1}}),
        -1.7, "max", 996, 997)
    # 22 Rab-type C-terminal Cys (CC / CXC)
    add("rabcys", pos_motif(3, {0: {'C': 0.6}, 1: {'C': 0.6}, 2: {'C': 1.0}}), -1.2, "max",
        997, 998)
    # 23 poly-acidic / charged coiled-coil-ish region (E/K-rich) -> cytoskeletal/cytoplasmic & golgins
    cc = vec({'E': 1.0, 'K': 0.6, 'R': 0.4, 'Q': 0.6, 'L': 0.5, 'A': 0.4, 'D': 0.3}, -0.6)
    add("coil", np.tile(cc, (28, 1)), -14.0, "max")

    K = len(filters)
    col = {n: i for i, n in enumerate(names)}
    V = np.zeros((6, K))
    b = np.zeros(6)

    def setv(c, d):
        for n, x in d.items():
            V[c, col[n]] += x

    # Offset removal: z_nuc - 3*pres = frac_present * mean(NUC), etc.
    # Derived composition terms are scaled so typical spread is about +-1.
    def comp(c, nuc=0.0, kdm=0.0):
        V[c, col["nuc_comp"]] += 6.0 * nuc
        V[c, col["pres"]] += -18.0 * nuc
        V[c, col["kd_mean"]] += 1.5 * kdm
        V[c, col["pres"]] += -7.5 * kdm

    # 0 Cytoplasm: default for soluble proteins lacking sorting signals
    comp(0, nuc=-0.3, kdm=0.3)
    setv(0, {"sp": -1.2, "anchor": -0.8, "tm_max": -0.8, "tm_mean": -8.0, "mts": -0.4,
             "kdel": -1.0, "cys": -10.0, "zf_max": -0.5, "nls": -0.15, "pts1": -0.3,
             "coil": 0.15, "cterm_tm": -0.3})
    b[0] = 0.0

    # 1 Nucleus
    comp(1, nuc=1.0, kdm=-0.3)
    setv(1, {"sp": -1.2, "anchor": -0.8, "tm_max": -0.8, "tm_mean": -8.0, "mts": -0.6,
             "nls": 0.5, "nls_bip": 0.3, "zf_max": 2.0, "zf_mean": 3.0, "rs": 0.5,
             "kdel": -1.0, "pts1": -0.3, "cys": -5.0})
    b[1] = -0.3

    # 2 Cell membrane
    comp(2, kdm=0.3)
    setv(2, {"tm_max": 0.8, "tm_mean": 10.0, "tm_long": 0.4, "sp": 0.2, "anchor": 0.2,
             "cterm_tm": 0.3, "pdz": 0.5, "myr": 0.5, "caax": 0.6, "kdel": -2.0,
             "kkxx": -1.0, "mts": -0.4, "zf_max": -0.5, "cys": 5.0})
    b[2] = -0.8

    # 3 Endoplasmic reticulum
    setv(3, {"sp": 0.6, "anchor": 0.5, "tm_max": 0.6, "tm_mean": 5.0, "tm_long": -0.4,
             "kdel": 2.5, "kkxx": 2.0, "cterm_tm": 0.4, "mts": -0.3, "zf_max": -0.5,
             "rabcys": 0.2, "pdz": -0.4, "myr": -0.2})
    comp(3, nuc=-0.3)
    b[3] = -1.2

    # 4 Mitochondrion
    setv(4, {"mts": 0.6, "sp": -2.0, "anchor": -0.5, "tm_max": -0.3, "tm_mean": -2.0,
             "cterm_tm": 0.2, "zf_max": -0.5, "kdel": -0.5, "nls": -0.1})
    comp(4, nuc=-0.3)
    b[4] = -1.2

    # 5 Golgi apparatus
    setv(5, {"anchor": 1.2, "sp": 0.3, "tm_max": 0.2, "tm_mean": -2.0, "tm_long": -0.3,
             "myr": 0.3, "rabcys": 0.6, "kdel": 0.2, "coil": 0.1, "mts": -0.3,
             "zf_max": -0.5})
    comp(5, nuc=-0.2)
    b[5] = -1.5

    build.names = names
    return {"filters": filters, "V": V, "b": b}
