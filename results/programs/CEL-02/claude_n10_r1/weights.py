import numpy as np

# ---------------------------------------------------------------------------
# Hand-written marker-gene model for 7 CITE-seq-defined PBMC populations.
#
# Structure
#   * B / CD14 mono / NK logits are linear lineage scores (W0).
#   * The 4 T-cell classes are gated by a T-lineage score through a ReLU layer:
#       h_c = relu(G * (T_lin - theta) + S_c)
#     so the T-subtype score S_c (naive / memory / CD8 / Treg programmes) only
#     matters in cells that look like T cells, and myeloid/B expression of
#     "memory" genes (S100A4, ANXA1, LGALS1...) or "naive" genes (CCR7, SELL,
#     BACH2...) cannot leak into the T-class logits.
# Every gene-set score is a weighted mean of log-normalised expression.
# ---------------------------------------------------------------------------

# --- lineage gene sets ------------------------------------------------------
B_SET = {
    'CD79A': 1.0, 'CD79B': 0.7, 'MS4A1': 1.0, 'CD19': 0.5, 'BANK1': 0.7,
    'CD22': 0.5, 'PAX5': 0.5, 'VPREB3': 0.5, 'FCRLA': 0.5, 'BLK': 0.5,
    'IGHM': 0.4, 'IGHD': 0.5, 'TNFRSF13C': 0.5, 'LINC00926': 0.5,
    'FCRL1': 0.3, 'TCL1A': 0.3,
}
M_SET = {
    'CD14': 1.0, 'LYZ': 0.5, 'S100A8': 0.4, 'S100A9': 0.4, 'S100A12': 0.5,
    'FCN1': 0.6, 'VCAN': 0.7, 'CSF3R': 0.5, 'MNDA': 0.5, 'CD68': 0.4,
    'CST3': 0.3, 'TYMP': 0.3, 'SERPINA1': 0.4, 'MS4A6A': 0.4, 'CD36': 0.5,
}
NK_SET = {
    'GNLY': 0.4, 'NKG7': 0.4, 'KLRD1': 0.6, 'KLRF1': 1.0, 'NCAM1': 0.8,
    'PRF1': 0.5, 'GZMB': 0.4, 'SH2D1B': 0.8, 'SPON2': 0.6, 'CLIC3': 0.4,
    'KLRC1': 0.5, 'CD160': 0.5, 'FGFBP2': 0.4, 'TYROBP': 0.3,
    'FCER1G': 0.3, 'IL2RB': 0.4,
}
T_SET = {
    'CD3E': 0.8, 'CD3D': 0.8, 'CD3G': 0.7, 'TRAC': 0.6, 'TRBC1': 0.4,
    'TRBC2': 0.4, 'CD5': 0.6, 'CD6': 0.6, 'CD28': 0.6, 'BCL11B': 0.6,
    'TRAT1': 0.6,
}
# T-specific genes that NK cells lack (penalise NK)
T_NOT_NK = {'CD3D': 1.0, 'CD3G': 0.6, 'TRAC': 0.8, 'CD5': 0.8, 'CD6': 0.5,
            'CD28': 0.5, 'TRBC1': 0.3, 'BCL11B': 0.3}
# NK / myeloid / B genes that T cells lack (penalise T)
NOT_T = {'KLRF1': 1.0, 'SH2D1B': 0.8, 'GNLY': 0.2, 'TYROBP': 0.4,
         'FCER1G': 0.4, 'LYZ': 0.3, 'CD79A': 0.4, 'MS4A1': 0.4, 'CST3': 0.3}

# --- T-subtype gene sets ----------------------------------------------------
CD8_SET = {'CD8A': 1.0, 'CD8B': 1.2, 'LINC02446': 0.4, 'CRTAM': 0.2,
           'S100B': 0.2}
CD4_SET = {'CD4': 1.0, 'CD40LG': 0.6}
NAIVE_SET = {
    'CCR7': 0.8, 'SELL': 0.4, 'LEF1': 0.9, 'TCF7': 0.3, 'NOSIP': 0.4,
    'LRRN3': 0.6, 'FHIT': 0.5, 'PIK3IP1': 0.3, 'TSHZ2': 0.3, 'BACH2': 0.3,
    'PRKCA': 0.3, 'SATB1': 0.3, 'ACTN1': 0.4, 'CHI3L2': 0.3, 'NUCB2': 0.3,
    'ADTRP': 0.3, 'PECAM1': 0.2,
}
MEM_SET = {
    'S100A4': 0.6, 'ITGB1': 0.5, 'AQP3': 0.4, 'ANXA1': 0.5, 'KLRB1': 0.3,
    'IL32': 0.6, 'GZMK': 0.4, 'CCL5': 0.3, 'GZMA': 0.2, 'LGALS3': 0.3, 'CD58': 0.3, 'PLP2': 0.2, 'TIMP1': 0.4, 'LGALS1': 0.4,
    'S100A11': 0.4, 'SH3BGRL3': 0.2, 'ANXA2': 0.3,
    'PTGER2': 0.3, 'EMP3': 0.3, 'S100A10': 0.3, 'LMNA': 0.3,
}
NKSPEC_SET = {'KLRF1': 1.0, 'SH2D1B': 0.8, 'NCAM1': 0.6, 'FCER1G': 0.6,
              'TYROBP': 0.6}
IL7R_SET = {'IL7R': 1.0}
TREG_SET = {
    'FOXP3': 2.0, 'RTKN2': 1.5, 'IL2RA': 1.0, 'CTLA4': 0.6, 'TIGIT': 0.3,
    'FCRL3': 0.3, 'LAIR2': 0.5, 'IKZF2': 0.6, 'TNFRSF4': 0.2, 'F5': 0.2,
    'HACD1': 0.2, 'AC133644.2': 0.3, 'TNFRSF1B': 0.3, 'TBC1D4': 0.3,
    'BATF': 0.2, 'ENTPD1': 0.2, 'IL1R2': 0.2,
}
# effector / cytotoxic programme: CD8 TEMRA (counted as CD8_naive_T here)
CTX_SET = {'GZMH': 1.0, 'GZMB': 0.6, 'FGFBP2': 0.8, 'GNLY': 0.5,
           'NKG7': 0.4, 'CCL5': 0.3, 'PRF1': 0.5}

SETS = dict(B=B_SET, M=M_SET, NK=NK_SET, T=T_SET, TnNK=T_NOT_NK, nT=NOT_T,
            CD8=CD8_SET, CD4=CD4_SET, N=NAIVE_SET, Mem=MEM_SET, Tr=TREG_SET,
            NKs=NKSPEC_SET, IL7R=IL7R_SET, CTX=CTX_SET)

# Each class score is a linear combination of set scores (weighted means).
#   Lineage scale: true-type set scores are ~1.5-3 (log units).
LIN = {
    'B_cell':        {'B': 4.0},
    'CD14_monocyte': {'M': 3.0},
    'NK_cell':       {'NK': 3.0, 'NKs': 2.0, 'TnNK': -4.0},
}
LIN_BIAS = {'B_cell': -1.0, 'CD14_monocyte': -1.0, 'NK_cell': -1.0}

# T gate: G * (T_lin) + subtype - offset
T_GATE = {'T': 2.0, 'TnNK': 2.0, 'nT': -3.0, 'NKs': -3.0}
T_GATE_BIAS = -1.0
# CD8_naive_T is CD45RA+CD45RO- by protein, which also captures CD8 TEMRA, so
# the CD8 class is defined by CD8 genes only (no naive/memory terms).
SUB = {
    'CD4_memory_T': {'Mem': 2.0, 'N': -2.0, 'CD8': -6.0, 'CD4': 0.5, 'Tr': -4.0,
                     'CTX': -1.0},
    'CD8_naive_T':  {'CD8': 6.0, 'CD4': -1.0, 'Tr': -3.0, 'CTX': 0.5},
    'CD4_naive_T':  {'Mem': -2.0, 'N': 2.0, 'CD8': -6.0, 'CD4': 0.5, 'Tr': -3.0,
                     'CTX': -1.0},
    # Tregs are mostly memory-phenotype but ~1/3 are CD45RA+: half the
    # memory-vs-naive contrast.
    'Treg':         {'Tr': 12.0, 'Mem': 1.0, 'N': -1.0, 'CD8': -6.0, 'CD4': 0.5,
                     'IL7R': -0.7, 'CTX': -1.0},
}
SUB_BIAS = {'CD4_memory_T': 0.0, 'CD8_naive_T': -2.0, 'CD4_naive_T': 0.0,
            'Treg': -1.5}


def set_vector(gset, idx, n):
    v = np.zeros(n)
    tot = sum(gset.values())
    for g, w in gset.items():
        if g in idx:
            v[idx[g]] += w / tot
    return v


def build(features, classes):
    n = len(features)
    idx = {g: i for i, g in enumerate(features)}
    sv = {k: set_vector(s, idx, n) for k, s in SETS.items()}
    C = len(classes)
    W0 = np.zeros((C, n))
    b = np.zeros(C)
    for c, comb in LIN.items():
        k = classes.index(c)
        for s, w in comb.items():
            W0[k] += w * sv[s]
        b[k] = LIN_BIAS[c]
    tcls = list(SUB.keys())
    H = len(tcls)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for h, c in enumerate(tcls):
        for s, w in T_GATE.items():
            W1[h] += w * sv[s]
        for s, w in SUB[c].items():
            W1[h] += w * sv[s]
        b1[h] = T_GATE_BIAS + SUB_BIAS[c]
        W2[classes.index(c), h] = 1.0
    return {'W0': W0.astype(np.float32), 'b': b.astype(np.float32),
            'W1': W1.astype(np.float32), 'b1': b1.astype(np.float32),
            'W2': W2.astype(np.float32)}
