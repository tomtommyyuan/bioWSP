"""Hand-set convolutional model of human protein subcellular location.

Every number below is chosen by hand from known sorting signals:
signal peptides, transmembrane helices, signal anchors, mitochondrial
presequences, nuclear localisation signals, C2H2 zinc fingers, C-terminal
retention / anchoring motifs and amino-acid composition.  Nothing is fitted.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Kyte-Doolittle hydropathy
KD = {'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8, 'G': -0.4, 'H': -3.2,
      'I': 4.5, 'K': -3.9, 'L': 3.8, 'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5,
      'R': -4.5, 'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3}

N = 1000
HALF = 500


def vec(d, default=0.0):
    v = np.full(20, default, dtype=float)
    for a, x in d.items():
        for ch in a:
            v[IDX[ch]] = x
    return v


def kd_vec():
    return np.array([KD[a] for a in AA], dtype=float)


def uniform_filter(w, v):
    return np.tile(np.asarray(v, dtype=float) / w, (w, 1))


def positional(w, spec):
    """spec: {position: {aa_string: weight}}"""
    W = np.zeros((w, 20))
    for p, d in spec.items():
        W[p] += vec(d)
    return W


def build(features, classes):
    F = []      # list of filters
    names = []

    def add(name, weight, bias, pool, start, end):
        weight = np.asarray(weight, dtype=float)
        F.append({'weight': weight, 'bias': float(bias), 'pool': pool,
                  'start': int(start), 'end': int(end)})
        names.append(name)

    kd = kd_vec()

    # --- secretory-pathway signals -------------------------------------
    # signal peptide h-region: 12 residues with mean hydropathy > 1.9 near the N-terminus
    add('sp', uniform_filter(12, kd), -1.6, 'max', 0, 22)
    # signal anchor / N-terminal TM: 20-residue stretch, mean hydropathy > 1.6, within the first ~65
    add('nterm_tm', uniform_filter(20, kd), -1.6, 'max', 0, 25)
    # transmembrane helices further along (first window, after the signal region)
    add('tm_max_w1', uniform_filter(20, kd), -1.6, 'max', 40, HALF - 19)
    add('tm_cnt_w1', uniform_filter(20, kd), -1.6, 'mean', 40, HALF - 19)
    # transmembrane helices in the C-terminal window
    add('tm_max_w2', uniform_filter(20, kd), -1.6, 'max', HALF, N - 19)
    add('tm_cnt_w2', uniform_filter(20, kd), -1.6, 'mean', HALF, N - 19)
    # C-terminal hydrophobic tail (tail anchor / GPI signal), within the last ~35 residues
    add('cterm_hyd', uniform_filter(16, kd), -1.8, 'max', N - 35, N - 16 + 1)

    # --- mitochondrial presequence ------------------------------------------
    mts = vec({'R': 0.30, 'K': 0.08, 'A': 0.08, 'L': 0.12, 'S': 0.08, 'F': 0.08,
               'I': 0.06, 'V': 0.03, 'M': 0.04, 'W': 0.06, 'T': 0.05, 'G': -0.03,
               'Y': 0.03, 'Q': 0.0, 'H': 0.0, 'C': 0.0, 'N': -0.03, 'P': -0.05,
               'D': -0.45, 'E': -0.45})
    add('mts', np.tile(mts, (25, 1)), -0.9, 'max', 1, 3)
    add('mts_short', np.tile(mts, (15, 1)), -0.55, 'max', 1, 6)
    add('mts_soft', np.tile(mts, (25, 1)), -0.4, 'max', 1, 3)
    # N-myristoylation: M-G-x-x-x-[STACN] at the N-terminus
    myr = positional(6, {0: {'M': 0.5}, 1: {'G': 1.5}, 5: {'S': 0.7, 'T': 0.7, 'A': 0.4, 'C': 0.4, 'N': 0.3},
                         2: {'P': -0.5}, 3: {'P': -0.3}})
    add('myr', myr, -2.0, 'max', 0, 1)
    # type II signal anchor: long, very hydrophobic stretch starting within ~35 residues
    add('sig_anchor', uniform_filter(18, kd), -1.8, 'max', 6, 30)
    # N-terminal anchor right at the start, no cytoplasmic tail (P450-like ER anchors)
    add('er_anchor', uniform_filter(18, kd), -1.8, 'max', 0, 6)

    # --- nuclear signals ---------------------------------------------------
    nls = vec({'K': 1.0, 'R': 1.0, 'H': 0.3, 'P': 0.2, 'D': -0.6, 'E': -0.6})
    add('nls_max', np.tile(nls, (6, 1)), -3.5, 'max', 0, N - 6 + 1)
    add('nls_cnt', np.tile(nls, (6, 1)), -3.5, 'mean', 0, HALF - 5)
    # C2H2 zinc finger C-x2-C-x3-F-x5-L-x2-H-x3-H
    zf = positional(21, {0: {'C': 1.0}, 3: {'C': 1.0}, 7: {'F': 0.5, 'Y': 0.3},
                         13: {'L': 0.5}, 16: {'H': 1.0}, 20: {'H': 1.0}})
    add('znf_cnt', zf, -3.2, 'mean', 0, HALF - 20)
    # homeodomain helix-3 signature W-F-x-N-R-R
    hox = positional(6, {0: {'W': 1.0}, 1: {'F': 1.0, 'Y': 0.5}, 2: {'Q': 0.5, 'K': 0.3},
                         3: {'N': 1.0}, 4: {'R': 1.0, 'K': 0.5}, 5: {'R': 0.6, 'K': 0.5}})
    add('homeobox', hox, -3.5, 'max', 0, N - 6 + 1)
    # RS / SR dipeptide repeats (splicing factors)
    rs = np.tile(vec({'R': 0.5, 'S': 0.5, 'K': 0.1, 'D': 0.1, 'E': 0.1}), (10, 1))
    add('rs_rep', rs, -3.5, 'max', 0, N - 10 + 1)
    # long basic/disordered region: 30-residue window rich in K/R/S/P/G, poor in hydrophobics
    bas = vec({'K': 1.0, 'R': 1.0, 'S': 0.4, 'P': 0.3, 'G': 0.3, 'Q': 0.2, 'H': 0.2,
               'L': -0.4, 'I': -0.5, 'V': -0.5, 'F': -0.5, 'D': -0.3, 'E': -0.2,
               'C': -0.3, 'W': -0.3, 'Y': -0.2, 'A': -0.1, 'M': -0.2, 'T': 0.1, 'N': 0.1})
    add('basic_seg', np.tile(bas, (30, 1)) / 30.0, -0.25, 'max', 0, N - 30 + 1)

    # --- composition (first window; bias keeps relu linear) ------------------
    # nuclear-vs-cytoplasmic composition axis
    nuc_comp = vec({'K': 0.6, 'R': 0.6, 'S': 0.6, 'P': 0.4, 'Q': 0.4, 'H': 0.3, 'E': 0.2,
                    'G': 0.1, 'N': 0.1, 'T': 0.1, 'A': -0.2, 'D': -0.1,
                    'L': -0.4, 'V': -0.6, 'I': -0.6, 'F': -0.6, 'C': -0.3, 'W': -0.5,
                    'Y': -0.4, 'M': -0.3})
    add('nuc_comp', nuc_comp[None, :], 2.0, 'mean', 0, HALF)
    # cysteine richness (extracellular / secretory domains)
    add('cys_comp', vec({'C': 1.0})[None, :], 0.0, 'mean', 0, HALF)

    # --- C-terminal motifs (last residues of the record) ---------------------
    kdel = positional(4, {0: {'K': 1.0, 'H': 0.7, 'R': 0.5}, 1: {'D': 1.0, 'E': 0.3},
                          2: {'E': 1.0}, 3: {'L': 1.0}})
    add('kdel', kdel, -2.5, 'max', N - 4, N - 4 + 1)
    kkxx = positional(5, {0: {'K': 0.5, 'R': 0.3}, 1: {'K': 0.7, 'R': 0.4},
                          2: {'K': 1.0, 'R': 0.5}, 3: {'D': -0.5, 'E': -0.5},
                          4: {'D': -0.5, 'E': -0.5}})
    add('kkxx', kkxx, -1.2, 'max', N - 5, N - 5 + 1)
    skl = positional(3, {0: {'S': 1.0, 'A': 0.8, 'C': 0.6}, 1: {'K': 1.0, 'R': 0.8, 'H': 0.6},
                         2: {'L': 1.0, 'M': 0.6}})
    add('pts1', skl, -2.3, 'max', N - 3, N - 3 + 1)
    caax = positional(4, {0: {'C': 1.5}, 1: {'V': .5, 'I': .5, 'L': .5, 'A': .4, 'M': .4, 'S': .2, 'T': .2},
                          2: {'V': .5, 'I': .5, 'L': .5, 'A': .4, 'M': .4, 'F': .3},
                          3: {'M': .3, 'S': .3, 'L': .3, 'Q': .3, 'A': .3, 'F': .2}})
    add('caax', caax, -2.2, 'max', N - 4, N - 4 + 1)
    rabcc = positional(4, {1: {'C': 0.8}, 2: {'C': 0.8}, 3: {'C': 0.8}})
    add('rab_cc', rabcc, -1.2, 'max', N - 4, N - 4 + 1)
    pdz = positional(3, {0: {'S': 1.0, 'T': 1.0}, 2: {'V': 1.0, 'I': 0.7, 'L': 0.7}})
    add('pdz', pdz, -1.5, 'max', N - 3, N - 3 + 1)

    # --- coiled coil (heptad a/d hydrophobic) ----------------------------------
    # heptad abcdefg; window starts at a 'd' position (index 0)
    cc = np.zeros((28, 20))
    for p in range(28):
        ph = p % 7          # 0=d 1=e 2=f 3=g 4=a 5=b 6=c
        if ph == 0:
            cc[p] += vec({'L': 0.5, 'I': 0.3, 'V': 0.3, 'M': 0.3, 'A': 0.2, 'F': 0.2, 'Y': 0.1})
        elif ph == 4:
            cc[p] += vec({'I': 0.4, 'V': 0.4, 'L': 0.4, 'M': 0.3, 'A': 0.2, 'N': 0.2})
        elif ph in (1, 3):
            cc[p] += vec({'E': 0.15, 'K': 0.12, 'Q': 0.1, 'R': 0.1, 'A': 0.05, 'D': 0.05,
                          'P': -0.8, 'G': -0.2})
        else:
            cc[p] += vec({'E': 0.1, 'K': 0.1, 'Q': 0.08, 'R': 0.08, 'A': 0.05, 'D': 0.05, 'S': 0.03,
                          'P': -0.8, 'G': -0.2, 'L': -0.1, 'I': -0.1, 'V': -0.1,
                          'F': -0.15, 'W': -0.15, 'Y': -0.1})
    add('coil', cc, -2.0, 'mean', 0, N - 28 + 1)

    K = len(F)
    col = {n: i for i, n in enumerate(names)}
    V = np.zeros((6, K))
    b = np.zeros(6)

    def setw(cls, d):
        for n, x in d.items():
            V[cls, col[n]] = x

    CYT, NUC, MEM, ER, MIT, GOL = range(6)

    # Typical feature scales: sp, nterm_tm, tm_max ~0..1.5; tm_cnt ~0..0.1 per window;
    # mts ~0..1.5; nls_max 0..2.5; nls_cnt ~0..0.05; znf_cnt ~0..0.05; basic_seg 0..0.4;
    # nuc_comp ~2+-0.1; cys_comp ~0..0.05; motif features 0..1.5; coil ~0..0.1.
    setw(CYT, {'sp': -2.5, 'nterm_tm': -2.0, 'tm_max_w1': -1.5, 'tm_max_w2': -1.5,
               'tm_cnt_w1': -10, 'tm_cnt_w2': -10, 'cterm_hyd': -0.8,
               'mts': -1.5, 'znf_cnt': -30, 'nls_max': -0.2, 'basic_seg': -1.0,
               'nuc_comp': -4.0, 'cys_comp': -10, 'kdel': -2, 'pts1': -0.5,
               'caax': 0.5, 'coil': 25.0, 'homeobox': 0.0, 'rs_rep': 0.0})
    V[CYT, col['nls_max']] = -0.2
    b[CYT] = 8.0

    setw(NUC, {'sp': -2.5, 'nterm_tm': -2.0, 'tm_max_w1': -1.5, 'tm_max_w2': -1.5,
               'tm_cnt_w1': -10, 'tm_cnt_w2': -10, 'cterm_hyd': -0.5,
               'mts': -1.5, 'znf_cnt': 60, 'nls_max': 0.6, 'nls_cnt': 35,
               'basic_seg': 4.0, 'nuc_comp': 8.0, 'cys_comp': -10, 'kdel': -2,
               'pts1': -0.5, 'caax': -0.5, 'coil': 0.0, 'homeobox': 2.0, 'rs_rep': 2.0})
    b[NUC] = -16.5

    setw(MEM, {'sp': 0.3, 'nterm_tm': 0.8, 'tm_max_w1': 1.2, 'tm_max_w2': 1.2,
               'tm_cnt_w1': 120, 'tm_cnt_w2': 120, 'cterm_hyd': 0.5, 'myr': 3.0,
               'mts': -1.0, 'znf_cnt': -20, 'nls_max': -0.2, 'nuc_comp': -2.0,
               'cys_comp': 20, 'kdel': -2, 'kkxx': -0.3, 'caax': 1.0, 'pdz': 1.5,
               'pts1': -0.5})
    b[MEM] = 2.5

    setw(ER, {'sp': 1.5, 'nterm_tm': 1.5, 'sig_anchor': 0.5, 'er_anchor': 25.0, 'tm_max_w1': 1.0, 'tm_max_w2': 1.0,
              'tm_cnt_w1': 20, 'tm_cnt_w2': 20, 'cterm_hyd': 8.0,
              'mts': -0.8, 'znf_cnt': -20, 'nls_max': -0.2, 'nuc_comp': -2.0,
              'kdel': 25.0, 'kkxx': 3.0, 'pts1': -0.5})
    b[ER] = 1.0

    setw(MIT, {'sp': -3.0, 'nterm_tm': -2.0, 'tm_max_w1': -0.3, 'tm_max_w2': -0.3,
               'tm_cnt_w1': -8, 'tm_cnt_w2': -8, 'cterm_hyd': 0.3,
               'mts': 3.0, 'mts_short': 0.0, 'mts_soft': 0.0, 'znf_cnt': -30, 'nls_max': -0.3, 'basic_seg': -1.0,
               'nuc_comp': -15.0, 'cys_comp': -10, 'kdel': -2, 'pts1': -0.8})
    b[MIT] = 27.0   # constant offset only (cancels the ~-30 from nuc_comp); ranking unchanged

    setw(GOL, {'sp': 0.5, 'nterm_tm': 2.0, 'sig_anchor': 6.0, 'er_anchor': -1.0,
               'tm_max_w1': 1.0, 'tm_max_w2': 1.0,
               'tm_cnt_w1': 0, 'tm_cnt_w2': 0, 'cterm_hyd': 3.0,
               'mts': -0.8, 'znf_cnt': -20, 'nls_max': -0.2, 'nuc_comp': -1.0,
               'kdel': 2.0, 'rab_cc': 3.0, 'coil': 30.0, 'pts1': -0.5, 'myr': 3.0})
    b[GOL] = -1.0

    FEATURE_NAMES[:] = names
    return {'filters': F, 'V': V, 'b': b}


FEATURE_NAMES = []
