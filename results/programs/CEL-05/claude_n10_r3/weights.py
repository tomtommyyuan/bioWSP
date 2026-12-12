import numpy as np

# ---------------------------------------------------------------------------
# Hand-written marker-gene classifier for 16 PBMC populations.
# Every class logit is a sum of "module scores"; a module score is the
# weighted mean of the log-normalised expression of a set of marker genes.
# Lineage modules (T, NK, B, myeloid, cDC2, pDC) get a large coefficient so
# that they decide the lineage; within-lineage modules (naive/memory,
# CD4/CD8, cytotoxic, Treg, MAIT, gdT, NK dim/bright, CD14/CD16, B naive/
# memory) then decide the subtype.
# ---------------------------------------------------------------------------

MOD = {
    # ---- lineages ----
    'T': {'CD3E': 1, 'CD3D': 1, 'CD3G': 1, 'BCL11B': 1, 'CD5': 0.7, 'CD6': 0.7,
          'TRAT1': 0.7, 'CD28': 0.5},
    'Tcore': {'CD3E': 1, 'CD3D': 1, 'CD3G': 1, 'BCL11B': 0.7, 'CD5': 0.5, 'CD6': 0.5, 'TRAT1': 0.5},
    'NK': {'KLRF1': 1, 'SH2D1B': 1, 'NCAM1': 0.5, 'TYROBP': 1, 'FCER1G': 0.5, 'KLRD1': 1,
           'GNLY': 1, 'NKG7': 1, 'PRF1': 1, 'NMUR1': 0.5},
    'B': {'MS4A1': 1, 'CD79A': 1, 'CD79B': 1, 'CD19': 1, 'BANK1': 1, 'PAX5': 1, 'CD22': 1,
          'VPREB3': 0.7, 'FCRLA': 0.7, 'BLK': 0.7},
    'My': {'LYZ': 1, 'S100A9': 1, 'S100A8': 1, 'FCN1': 1, 'CST3': 1, 'CTSS': 1, 'LST1': 1,
           'AIF1': 1, 'MNDA': 1, 'SPI1': 1, 'CD68': 0.7, 'FCER1G': 0.5, 'TYROBP': 0.5},
    'cDC': {'CD1C': 1.5, 'FCER1A': 1.5, 'CLEC10A': 1.5, 'HLA-DQA1': 1, 'HLA-DQB1': 0.5,
            'ENHO': 1, 'PKIB': 1},
    'pDC': {'LILRA4': 1.5, 'CLEC4C': 1.5, 'IL3RA': 1, 'SERPINF1': 1, 'PTCRA': 1, 'SCT': 1,
            'LRRC26': 1, 'TCF4': 1, 'PLD4': 1, 'ITM2C': 0.7, 'JCHAIN': 0.7, 'SMPD3': 0.7,
            'TPM2': 0.7},
    # ---- T-cell subsets ----
    'CD4': {'CD4': 1, 'CD40LG': 1},
    'CD8': {'CD8A': 1, 'CD8B': 1},
    'CD8B': {'CD8B': 1},
    'NKonly': {'KLRF1': 1, 'SH2D1B': 1, 'NCAM1': 0.5, 'NMUR1': 0.5, 'TYROBP': 1, 'FCER1G': 1},
    'naive': {'CCR7': 1, 'LEF1': 1, 'TCF7': 0.5, 'SELL': 1, 'NOSIP': 0.5, 'PIK3IP1': 0.5,
              'LRRN3': 1, 'BACH2': 0.5, 'FHIT': 0.5, 'NELL2': 0.5, 'MAL': 0.5},
    'mem': {'S100A4': 1, 'ANXA1': 1, 'KLRB1': 0.7, 'ITGB1': 1, 'AQP3': 0.5, 'CRIP1': 0.5,
            'LGALS1': 0.5, 'S100A11': 0.5, 'AHNAK': 0.5, 'ANXA2': 0.5},
    'cyto': {'CCL5': 1, 'NKG7': 1, 'GZMA': 1, 'GZMH': 1, 'GZMB': 0.5, 'CST7': 1, 'PRF1': 1,
             'GNLY': 1, 'FGFBP2': 0.5, 'KLRD1': 0.5, 'CCL4': 0.5},
    'GZMK': {'GZMK': 1},
    'TEM4': {'CCL5': 1.5, 'GZMA': 1, 'CST7': 0.5, 'CCL4': 0.3},
    'Treg': {'FOXP3': 1.5, 'IL2RA': 1, 'CTLA4': 1, 'RTKN2': 1, 'IKZF2': 1, 'TIGIT': 0.7,
             'FCRL3': 0.7, 'LAIR2': 0.7, 'AC133644.2': 0.5},
    'CD8n': {'S100B': 1, 'LINC02446': 1, 'CRTAM': 0.5, 'RGS10': 0.5, 'NELL2': 0.5},
    'MAIT': {'SLC4A10': 3, 'KLRB1': 0.7, 'NCR3': 0.7, 'ZBTB16': 1, 'RORC': 0.7, 'CCR6': 0.3,
             'ME1': 0.5, 'TRAV1-2': 1.5, 'CXCR6': 0.3, 'PRSS35': 0.7, 'RBM24': 0.7,
             'IL23R': 0.7, 'ADAM12': 0.5},
    'gd': {'TRDC': 2.5, 'TRGC1': 1.5, 'TRGC2': 0.5, 'TRDV2': 1.5, 'TRGV9': 1.5, 'TRDV1': 0.5},
    # ---- NK subsets ----
    'NKdim': {'FCGR3A': 1, 'FGFBP2': 1, 'SPON2': 1, 'MYOM2': 1, 'CX3CR1': 0.5, 'PRF1': 0.5,
              'GZMB': 0.5, 'GZMH': 0.5},
    'NKbright': {'GZMK': 1, 'XCL1': 1, 'XCL2': 1, 'SELL': 1, 'KLRC1': 0.5, 'NCAM1': 1,
                 'SPINK2': 1, 'TCF7': 0.5, 'IL7R': 0.5, 'GPR183': 0.5, 'TNFRSF11A': 0.5,
                 'SPTSSB': 0.5, 'PPP1R9A': 0.5, 'CAPG': 0.3, 'COTL1': 0.3},
    # ---- B subsets ----
    'Bnaive': {'TCL1A': 1.5, 'IGHD': 1.5, 'FCER2': 1, 'IL4R': 1, 'YBX3': 0.5, 'PLPP5': 0.5,
               'BACH2': 0.3},
    'Bmem': {'CD27': 1, 'AIM2': 1, 'TNFRSF13B': 1, 'IGHA1': 1, 'IGHG1': 1, 'IGHA2': 0.5,
             'IGHG2': 0.5, 'IGHG3': 0.5, 'SSPN': 1, 'CLECL1': 0.5, 'FCRL5': 0.5, 'COCH': 0.5,
             'LINC01857': 0.5, 'CRIP1': 0.5, 'ITGAX': 0.5},
    # ---- monocyte subsets ----
    'CD14': {'CD14': 1.5, 'S100A8': 1, 'S100A9': 0.5, 'S100A12': 1, 'VCAN': 1.5, 'FCN1': 0.5,
             'CSF3R': 1, 'LYZ': 0.5, 'CD36': 0.5},
    'CD16': {'FCGR3A': 1.5, 'MS4A7': 1, 'CDKN1C': 1.5, 'HES4': 1, 'RHOC': 1, 'SIGLEC10': 1,
             'TCF7L2': 0.7, 'VMO1': 0.7, 'IFITM2': 0.5, 'CX3CR1': 0.5, 'C1QA': 0.5, 'LST1': 0.3},
}

A = 6.0  # lineage weight

# class -> list of (module, coefficient)
SPEC = {
    'B_naive': [('B', A), ('Bnaive', 3), ('Bmem', -2)],
    'B_memory': [('B', A), ('Bmem', 3), ('Bnaive', -2)],
    'CD14_monocyte': [('My', A), ('CD14', 3), ('CD16', -3), ('Tcore', -2)],
    'CD16_monocyte': [('My', A), ('CD16', 3), ('CD14', -3), ('Tcore', -2)],
    'NK_CD56dim': [('NK', A), ('Tcore', -A - 2), ('NKonly', 3), ('NKdim', 3), ('NKbright', -2)],
    'NK_CD56bright': [('NK', A), ('Tcore', -A - 2), ('NKonly', 3), ('NKbright', 3),
                      ('NKdim', -2)],
    'cDC2': [('My', 4), ('cDC', 9), ('CD14', -1.5), ('CD16', -1), ('B', -3), ('pDC', -3),
             ('Tcore', -2)],
    'pDC': [('pDC', A)],
    'CD4_naive_T': [('T', A), ('CD4', 3), ('CD8', -3), ('naive', 3), ('mem', -2), ('cyto', -2),
                    ('GZMK', -1)],
    'CD4_TCM': [('T', A), ('CD4', 3), ('CD8', -3), ('naive', 1.5), ('mem', 1.5), ('cyto', -2),
                ('GZMK', -1)],
    'CD4_TEM': [('T', A), ('CD4', 3), ('CD8', -3), ('naive', -1), ('mem', 1), ('cyto', 0.5),
                ('TEM4', 3), ('GZMK', 2), ('MAIT', -3), ('gd', -3), ('NKonly', -2)],
    'Treg': [('T', A), ('CD4', 3), ('CD8', -3), ('naive', 0.5), ('mem', 0.5), ('cyto', -2),
             ('Treg', 8)],
    'CD8_naive_T': [('T', A), ('CD8', 3), ('CD8B', 1.5), ('CD4', -3), ('naive', 3), ('mem', -2),
                    ('cyto', -2), ('CD8n', 2)],
    'CD8_TEM': [('T', A), ('CD8', 3), ('CD8B', 1.5), ('CD4', -3), ('naive', -1.5), ('mem', 1),
                ('cyto', 3), ('GZMK', 1), ('NKonly', -2), ('MAIT', -3), ('gd', -3)],
    'MAIT': [('T', A), ('NKonly', -3), ('CD4', -4), ('CD8', 1), ('MAIT', 10), ('cyto', 1.5),
             ('naive', -1), ('GZMK', 1.5)],
    'gamma_delta_T': [('T', A), ('NKonly', -3), ('CD4', -2), ('gd', 9),
                      ('cyto', 1.5), ('naive', -1)],
}

BIAS = {
    'B_memory': 3.0,
    'CD16_monocyte': 3.3,
    'cDC2': 4.0,
    'CD4_naive_T': 1.8,
    'CD4_TEM': -2.4,
    'CD8_naive_T': -0.5,
    'CD8_TEM': -0.5,
    'NK_CD56bright': -1.3,
    'Treg': -0.3,
    'MAIT': -0.5,
    'gamma_delta_T': -0.5,
}


# (gene, threshold on ln(1+CP10k), {class: weight per unit above threshold})
# MAIT cells carry KLRB1 (CD161) among their most abundant transcripts, well above
# the level in KLRB1+ CD4 memory cells.
HIDDEN = [
    ('KLRB1', 3.0, {'MAIT': 1.5}),
]


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    for ci, c in enumerate(classes):
        for mod, coef in SPEC[c]:
            genes = {g: w for g, w in MOD[mod].items() if g in idx}
            tot = sum(abs(w) for w in genes.values())
            for g, w in genes.items():
                W0[ci, idx[g]] += coef * w / tot
        b[ci] = BIAS.get(c, 0.0)

    # Hidden ReLU units: threshold detectors on single genes, each feeding classes.
    W1 = np.zeros((len(HIDDEN), len(features)), dtype=np.float64)
    b1 = np.zeros(len(HIDDEN), dtype=np.float64)
    W2 = np.zeros((len(classes), len(HIDDEN)), dtype=np.float64)
    cidx = {c: i for i, c in enumerate(classes)}
    for h, (gene, thr, outs) in enumerate(HIDDEN):
        W1[h, idx[gene]] = 1.0
        b1[h] = -thr
        for c, w in outs.items():
            W2[cidx[c], h] = w
    return {'W0': W0.astype(np.float32), 'b': b.astype(np.float32),
            'W1': W1.astype(np.float32), 'b1': b1.astype(np.float32),
            'W2': W2.astype(np.float32)}
