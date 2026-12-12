import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Kyte-Doolittle hydropathy
KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5,
      'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8,
      'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}

L = 1000


def vec(d, default=0.0):
    v = np.full(20, default, dtype=float)
    for k, x in d.items():
        for a in k:
            v[IDX[a]] = x
    return v


def hydro_filter(w, thr, start, end, pool="max", scale=1.0):
    """Mean Kyte-Doolittle over a window of w residues, minus thr."""
    row = vec(KD) / w
    W = np.tile(row, (w, 1)) * scale
    return dict(weight=W, bias=-thr * scale, pool=pool, start=start, end=end)


def motif_filter(rows, bias, start, end, pool="max"):
    W = np.stack([vec(r) for r in rows])
    return dict(weight=W, bias=float(bias), pool=pool, start=start, end=end)


def build(features, classes):
    F = {}   # name -> filter
    C = {}   # name -> weights for the 6 classes (Cyto, Nuc, PM, ER, Mito, Golgi)

    # --- signal peptide h-region: 10-residue hydrophobic core within first ~40 residues
    F['sp'] = hydro_filter(10, 2.2, 0, 30)
    C['sp'] = [-2.0, -2.0, 0.4, 1.6, -1.0, 0.3]

    # --- signal anchor / N-terminal TM (type II, typical of Golgi enzymes)
    #     short basic cytoplasmic tail (6 residues) followed by a 16-residue strongly hydrophobic
    #     stretch; most cleaved signal peptides' h-regions are shorter than that.
    tail = {'KR': 0.15, 'DE': -0.1}
    anc = [tail] * 6 + [{a: KD[a] / 16 for a in AA}] * 16
    F['anchorN'] = motif_filter(anc, -2.1, 0, 35)
    C['anchorN'] = [-0.8, -0.8, 0.3, 0.5, -1.0, 4.5]

    # --- transmembrane helix anywhere (first window after N-term, second window)
    F['tm1'] = hydro_filter(19, 1.6, 40, 482)
    C['tm1'] = [-1.5, -1.5, 1.6, 1.0, 0.0, 0.7]
    F['tm2'] = hydro_filter(19, 1.6, 500, 982)
    C['tm2'] = [-1.5, -1.5, 1.6, 1.0, 0.0, 0.6]

    # --- number of TM helices (mean pooled, scaled so one TM ~ 0.25)
    F['tmcount'] = hydro_filter(19, 1.6, 0, 982, pool="mean", scale=50.0)
    C['tmcount'] = [-0.4, -0.4, 0.8, 0.8, 0.2, 0.0]

    # --- C-terminal (tail-anchor / GPI) hydrophobic segment
    F['tailC'] = hydro_filter(17, 1.6, 962, 984)
    C['tailC'] = [-0.5, -0.5, 0.3, 1.0, 0.6, 0.3]

    # --- mitochondrial targeting peptide: positive, hydrophobic, no acidic, first ~28 residues
    mts_row = {'R': 0.30, 'K': 0.10, 'D': -0.5, 'E': -0.5, 'L': 0.12, 'A': 0.10,
               'S': 0.08, 'F': 0.06, 'I': 0.04, 'V': 0.02, 'MW': 0.05, 'T': 0.02,
               'G': -0.08, 'N': -0.10, 'Q': -0.05, 'P': -0.10}
    F['mts'] = motif_filter([mts_row] * 25, -0.8, 0, 4)
    C['mts'] = [-0.4, -0.6, -0.3, -0.3, 2.5, -0.3]
    #     very N-terminal 16 residues: arginines, no acidic residues
    mts2_row = {'R': 0.35, 'K': 0.15, 'L': 0.15, 'AS': 0.10, 'F': 0.10, 'I': 0.08,
                'VW': 0.05, 'G': -0.05, 'Q': -0.05, 'N': -0.10, 'P': -0.15, 'DE': -0.7}
    F['mts2'] = motif_filter([mts2_row] * 16, -0.8, 0, 3)
    C['mts2'] = [-0.2, -0.3, -0.2, -0.2, 1.5, -0.2]

    # --- ER retrieval: KDEL / HDEL at the C-terminus
    F['kdel'] = motif_filter([{'K': 1.0, 'H': 0.8, 'R': 0.5},
                              {'D': 1.0, 'E': 0.3},
                              {'E': 1.0, 'D': 0.3},
                              {'L': 1.0}], -2.4, 996, 997)
    C['kdel'] = [-0.5, -0.5, -0.5, 3.0, -0.5, 0.0]

    # --- di-lysine ER retrieval (KKXX / KXKXX)
    F['kkxx'] = motif_filter([{'K': 0.5}, {'K': 1.0, 'R': 0.5}, {'K': 1.0, 'R': 0.5},
                              {}, {}], -1.4, 995, 996)
    C['kkxx'] = [0.0, 0.0, 0.0, 1.5, 0.0, 0.5]

    # --- CAAX prenylation box
    ali = {'AILVM': 0.4, 'FT': 0.2}
    F['caax'] = motif_filter([{'C': 1.5}, ali, ali, {'SMQACL': 0.3}], -2.0, 996, 997)
    C['caax'] = [0.3, -0.2, 1.5, 0.0, -0.2, 0.3]

    # --- N-myristoylation MGxxxS/T
    F['myr'] = motif_filter([{'M': 0.5}, {'G': 1.5}, {}, {}, {}, {'S': 0.5, 'T': 0.4}],
                            -2.2, 0, 1)
    C['myr'] = [0.5, 0.0, 1.5, 0.0, 0.3, 1.0]

    # --- peroxisomal PTS1 (S/A/C)-(K/R/H)-L
    F['pts1'] = motif_filter([{'SAC': 1.0}, {'KRH': 1.0}, {'L': 1.0}], -2.5, 997, 998)
    C['pts1'] = [-0.5, -0.5, -0.5, -0.5, -0.5, -0.5]

    # --- nuclear localisation signal: cluster of basic residues
    F['nls'] = motif_filter([{'K': 0.5, 'R': 0.45, 'PH': 0.1, 'DE': -0.3}] * 7, -2.4, 0, 994)
    C['nls'] = [-0.2, 1.5, -0.3, -0.3, 0.0, -0.3]

    # --- C2H2 zinc finger  C-x2-C-x3-F-x5-L-x2-H-x3-H-TGEKP
    zf = [{}] * 26
    zf = [dict() for _ in range(26)]
    zf[0] = {'C': 1.0}; zf[3] = {'C': 1.0}; zf[7] = {'F': 0.5, 'Y': 0.3}
    zf[13] = {'L': 0.5, 'I': 0.2}; zf[16] = {'H': 1.0}; zf[20] = {'H': 1.0}
    zf[21] = {'T': 0.3}; zf[22] = {'G': 0.5}; zf[23] = {'E': 0.3}; zf[24] = {'K': 0.3}
    zf[25] = {'P': 0.5}
    F['znf'] = motif_filter(zf, -3.5, 0, 975)
    C['znf'] = [-0.5, 3.0, -0.5, -0.5, -0.5, -0.5]

    # --- RS / SR repeats (splicing factors)
    F['rs'] = motif_filter([{'RS': 0.35}] * 8, -2.0, 0, 993)
    C['rs'] = [-0.3, 2.0, -0.3, -0.3, -0.3, -0.3]

    # --- composition: nuclear-type residues vs cytoplasm-type residues,
    #     read on the first 300 and the last 300 residues
    pos = vec({'KR': 1.0, 'S': 0.8, 'PQ': 0.6, 'HE': 0.3, 'N': 0.2})
    neg = vec({'V': 0.8, 'AIFC': 0.6, 'GDYW': 0.4, 'LM': 0.3, 'T': 0.2})
    for nm, (s, e) in {'N': (0, 300), 'C': (700, 1000)}.items():
        F['cpos' + nm] = dict(weight=pos[None, :].copy(), bias=0.0, pool="mean", start=s, end=e)
        F['cneg' + nm] = dict(weight=neg[None, :].copy(), bias=0.0, pool="mean", start=s, end=e)
        C['cpos' + nm] = [-1.0, 2.5, -1.0, -2.0, -2.0, -2.0]
        C['cneg' + nm] = [1.0, -2.5, 1.0, 2.0, 2.0, 2.0]

    # --- homeodomain helix-3 signature  WFxNxR
    F['hox'] = motif_filter([{'W': 1.0}, {'F': 1.0, 'Y': 0.5}, {'Q': 0.5, 'K': 0.3, 'R': 0.3},
                             {'N': 1.0}, {'R': 1.0, 'K': 0.5}, {'R': 0.5, 'K': 0.3}], -3.5, 0, 995)
    C['hox'] = [-0.3, 2.5, -0.3, -0.3, -0.3, -0.3]

    # --- RRM RNP1  [KR]G[FY][GA]FVx[FY]
    F['rnp1'] = motif_filter([{'KR': 0.7}, {'G': 1.0}, {'FY': 1.0}, {'GA': 0.7}, {'F': 1.0, 'Y': 0.5},
                              {'VI': 0.7}, {}, {'FY': 0.7}], -4.5, 0, 993)
    C['rnp1'] = [0.0, 1.5, -0.3, -0.3, -0.3, -0.3]

    # --- protein kinase catalytic loop HRDLKPEN
    F['kin'] = motif_filter([{'H': 0.7, 'Y': 0.3}, {'R': 0.5}, {'D': 1.0}, {'L': 0.5, 'I': 0.3},
                             {'K': 0.7, 'A': 0.3, 'R': 0.3}, {'P': 0.5}, {'E': 0.5}, {'N': 1.0}],
                            -3.6, 0, 993)
    C['kin'] = [0.8, 0.0, 0.0, -0.3, -0.3, -0.3]

    # --- long (plasma-membrane-type) TM helix: 25 hydrophobic residues; ER/Golgi TMs are shorter
    F['longtm'] = hydro_filter(25, 1.7, 0, 976)
    C['longtm'] = [0.0, 0.0, 1.0, -0.6, 0.0, -0.6]

    # --- cytochrome P450 heme-binding signature (PROSITE PS00086), ER
    F['p450'] = motif_filter([{'FW': 1.0}, {'SGNH': 0.5}, {}, {'GD': 1.0}, {'F': -0.5},
                              {'RKHPT': 0.5}, {'P': -0.5}, {'C': 1.5}, {'LIVMFAP': 0.5},
                              {'GAD': 0.7}], -5.0, 0, 991)
    C['p450'] = [-0.3, -0.3, -0.3, 2.5, 0.3, -0.3]

    # --- mitochondrial carrier (SLC25) signature (PROSITE PS00215)
    F['mcf'] = motif_filter([{'P': 1.0}, {}, {'DE': 1.0}, {}, {'LIVAT': 0.4}, {'RK': 1.0},
                             {}, {'LRH': 0.4}, {'LIVMFY': 0.4}, {'QGAIVM': 0.3}], -3.8, 0, 991)
    C['mcf'] = [-0.3, -0.3, -0.3, -0.3, 2.0, -0.3]

    # --- coiled coil: 4 heptads, hydrophobic a/d, charged/polar elsewhere, no P/G
    #     (golgins, centrosomal and cytoskeletal proteins); mean pooled = coiled fraction
    ad = {'L': 0.5, 'I': 0.4, 'VM': 0.3, 'A': 0.1, 'PG': -1.0, 'DE': -0.1}
    eg = {'E': 0.3, 'K': 0.3, 'QR': 0.2, 'A': 0.1, 'P': -1.0, 'G': -0.3}
    bcf = {'EKQ': 0.2, 'AR': 0.15, 'SD': 0.05, 'P': -1.0, 'G': -0.3}
    hept = [ad, bcf, bcf, ad, eg, bcf, eg]
    F['cc'] = motif_filter(hept * 4, -6.0, 0, 973, pool="mean")
    F['cc']['weight'] = F['cc']['weight'] * 4.0
    F['cc']['bias'] = -16.8
    C['cc'] = [1.5, -0.5, -0.5, -0.5, -1.0, 3.5]

    # --- sequence length proxy (fraction of the 1000 positions that hold a residue)
    F['cover'] = dict(weight=np.ones((1, 20)), bias=0.0, pool="mean", start=0, end=1000)
    C['cover'] = [0.0, 0.5, 0.0, 0.0, -1.0, 0.0]

    names = list(F.keys())
    filters = []
    for n in names:
        f = F[n]
        filters.append(dict(weight=np.asarray(f['weight'], float), bias=float(f['bias']),
                            pool=f['pool'], start=int(f['start']), end=int(f['end'])))
    V = np.array([C[n] for n in names], dtype=float).T
    b = np.array([0.0, 0.0, -1.0, -1.5, -1.5, -2.0])
    return dict(filters=filters, V=V, b=b)
