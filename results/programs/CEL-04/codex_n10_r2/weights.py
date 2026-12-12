"""Hand-specified marker scores for the eight purified PBMC populations.

All coefficients are biological heuristics; build performs no fitting and no I/O.
"""

import numpy as np


def build(features, classes):
    idx = {gene: i for i, gene in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(cls, markers, scale=1.0):
        for gene, weight in markers.items():
            if gene in idx:
                W0[ci[cls], idx[gene]] += scale * weight

    add('B_cell', {
        'CD19': 1.3, 'MS4A1': 2.2, 'CD79A': 2.2, 'CD79B': 1.5,
        'CD22': 0.7, 'BANK1': 0.7, 'BLK': 0.6, 'PAX5': 0.8,
        'CD37': 0.35, 'CD74': 0.6, 'HLA-DRA': 0.3, 'HLA-DPB1': 0.2,
        'TCL1A': 0.8, 'IGLL5': 0.6, 'SPIB': 0.5, 'FCRLA': 0.6,
    })
    add('CD14_monocyte', {
        'CD14': 1.8, 'LYZ': 1.5, 'S100A8': 1.2, 'S100A9': 1.0,
        'S100A12': 0.7, 'FCN1': 1.0, 'VCAN': 0.7, 'CTSS': 0.5,
        'CST3': 0.5, 'TYROBP': 0.5, 'FCER1G': 0.35, 'LGALS3': 0.4,
        'LST1': 0.5, 'AIF1': 0.4, 'SERPINA1': 0.4, 'MS4A7': 0.4,
        'MNDA': 0.4, 'LILRB2': 0.5, 'CFD': 0.4,
    })
    add('CD34_progenitor', {
        'CD34': 2.5, 'SPINK2': 1.7, 'GATA2': 1.5, 'PRSS57': 1.8,
        'HLF': 1.2, 'MEIS1': 1.0, 'CYTL1': 1.3, 'EGFL7': 0.8,
        'SOX4': 0.8, 'DNTT': 0.7, 'AVP': 1.0, 'KIT': 1.2,
        'PROM1': 1.2, 'HOXA9': 0.8, 'MYB': 0.7, 'MECOM': 0.8,
        'CRHBP': 0.7, 'MLLT3': 0.6, 'GATA1': 0.5, 'HEMGN': 0.7,
        'MPO': 0.7, 'ELANE': 0.5, 'AZU1': 0.5, 'CTSG': 0.4,
    })
    add('NK_cell', {
        'NKG7': 1.0, 'GNLY': 1.6, 'GZMB': 0.7, 'GZMH': 0.5,
        'PRF1': 0.7, 'CTSW': 0.35, 'KLRD1': 0.8, 'KLRF1': 0.7,
        'KLRC1': 0.7, 'KLRC2': 0.5, 'NCR1': 0.6, 'NCAM1': 0.7,
        'FCER1G': 0.7, 'TYROBP': 0.5, 'FCGR3A': 0.5,
        'XCL1': 0.4, 'XCL2': 0.4, 'FGFBP2': 0.6, 'SH2D1B': 0.7,
        'S1PR5': 0.5,
    })

    tcell = {'CD3D': 1.0, 'CD3E': 1.0, 'CD3G': 0.8,
             'CD2': 0.3, 'CD5': 0.25, 'CD7': 0.15, 'LCK': 0.15,
             'LAT': 0.15, 'TRAT1': 0.25, 'THEMIS': 0.2}
    naive = {'CCR7': 0.6, 'TCF7': 0.5, 'LEF1': 0.65, 'SELL': 0.35,
             'MAL': 0.3, 'NOSIP': 0.25, 'LDHB': 0.3, 'PIK3IP1': 0.3,
             'LRRN3': 0.4, 'BACH2': 0.2, 'SATB1': 0.1, 'KLF2': 0.1}
    memory = {'S100A4': 0.9, 'S100A6': 0.35, 'IL7R': 0.55,
              'AQP3': 0.45, 'GPR183': 0.3, 'ANXA1': 0.35,
              'IL32': 0.15, 'LTB': 0.15, 'CD44': 0.2,
              'CD69': 0.15, 'RORA': 0.3, 'GZMK': 0.35, 'KLRB1': 0.4}
    treg = {'FOXP3': 2.5, 'IL2RA': 2.2, 'CTLA4': 2.0,
            'IKZF2': 1.3, 'IKZF4': 0.8, 'TIGIT': 0.9,
            'TNFRSF18': 0.9, 'TNFRSF4': 0.7, 'RTKN2': 0.8,
            'LRRC32': 0.7, 'FCRL3': 0.5, 'ENTPD1': 0.5,
            'CCR8': 0.6, 'LAYN': 0.6, 'S100A4': 0.4,
            'IL32': 0.3, 'LGALS1': 0.5, 'S100A6': 0.15,
            'CD4': 0.3, 'IL7R': -0.7, 'LRRN3': -0.3, 'CD40LG': -0.4}
    for cls in ['CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg']:
        add(cls, tcell)
        add(cls, {'LYZ': -0.3, 'CD79A': -0.5, 'MS4A1': -0.5,
                  'GNLY': -0.3, 'SPINK2': -0.2})
    add('NK_cell', tcell, -0.4)
    add('CD4_memory_T', memory)
    add('CD4_memory_T', naive, -0.3)
    add('CD4_memory_T', {'CD4': 1.0, 'CD40LG': 0.5,
                         'CD8A': -0.6, 'CD8B': -0.8})
    for cls in ['CD8_naive_T', 'CD4_naive_T']:
        add(cls, naive)
        add(cls, {'S100A4': -0.3, 'S100A6': -0.1})
    add('CD8_naive_T', {'CD8A': 1.5, 'CD8B': 2.0, 'CD4': -0.6,
                        'NELL2': 0.55, 'GZMM': 0.4, 'CCL5': 0.3,
                        'CTSW': 0.3, 'CD40LG': -0.3})
    add('CD4_naive_T', {'CD4': 1.0, 'CD40LG': 0.5, 'CD8A': -0.6,
                        'CD8B': -0.8})
    add('Treg', treg)
    add('Treg', naive, 0.15)
    add('Treg', {'CD8A': -0.6, 'CD8B': -0.8})
    # Sparse CD8 RNA should be positive evidence, not the default for all naive T cells.
    b[ci['CD4_naive_T']] = 2.0
    b[ci['CD8_naive_T']] = 1.0
    add('CD8_naive_T', {'NELL2': -0.4, 'GZMM': -0.2,
                       'CCL5': -0.15, 'CTSW': -0.15})
    add('CD8_naive_T', {'CD8A': 0.5, 'CD8B': 0.5})
    # Regulatory markers are often missed at this sequencing depth.
    b[ci['Treg']] = 0.5
    add('Treg', {'FOXP3': 2.5, 'IL2RA': 1.8, 'CTLA4': -0.5,
                 'IKZF2': 0.5, 'RTKN2': 0.7, 'TIGIT': 0.4})
    add('Treg', {'DUSP4': 0.8, 'DUSP5': 0.5, 'BATF': 0.5,
                 'MAF': 0.3, 'CCR4': 0.5, 'IL2RB': 0.5,
                 'PIM1': 0.3, 'CISH': 0.3, 'SOCS2': 0.4,
                 'TNFRSF9': 0.5, 'PDE3B': -0.8, 'SATB1': -0.5})
    add('Treg', {'RGS1': 0.7, 'RGS2': 0.3, 'TNFRSF4': 0.5,
                 'TNFRSF18': 0.5, 'CTLA4': 0.5})
    add('Treg', {'IKZF2': 1.2, 'RTKN2': 0.5, 'IL2RA': 1.0})
    add('CD4_memory_T', {'AQP3': 0.4, 'IL7R': 0.3, 'GPR183': 0.2,
                         'CD40LG': 0.3, 'RORA': 0.2})
    add('CD4_naive_T', {'CD40LG': 0.3})
    # Early lineage-primed progenitors may also express mature B/myeloid genes.
    W0[ci['CD34_progenitor']] *= 1.8
    b[ci['CD34_progenitor']] = 3.0
    add('CD34_progenitor', {'MPO': 0.8, 'ELANE': 1.0, 'AZU1': 0.7,
                           'CTSG': 0.7, 'PRTN3': 1.0, 'IGLL1': 1.2,
                           'VPREB1': 1.2, 'VPREB3': 0.6, 'MME': 0.7,
                           'SOX4': 0.3, 'STMN1': 0.3})
    add('CD34_progenitor', {'LYL1': 0.8, 'GFI1': 0.7, 'IL3RA': 0.7,
                           'BCL11A': 0.6, 'TCF4': 0.5, 'CLEC12A': 0.6})
    add('CD34_progenitor', tcell, -0.6)
    add('CD14_monocyte', {'CD34': -1.0, 'SPINK2': -0.6, 'GATA2': -0.8})
    add('B_cell', {'CD34': -1.0, 'SPINK2': -0.6, 'DNTT': -0.8})
    # A thresholded proliferation/development module supports cycling progenitors.
    W1 = np.zeros((2, len(features)), dtype=np.float32)
    for gene, weight in {'SOX4': 0.8, 'STMN1': 0.8, 'HMGB2': 0.5,
                         'TUBB': 0.4, 'CDK6': 0.6, 'CDCA7': 0.8,
                         'MCM3': 0.5, 'MCM5': 0.5, 'NUSAP1': 0.4}.items():
        if gene in idx:
            W1[0, idx[gene]] = weight
    if 'IL32' in idx:
        W1[1, idx['IL32']] = 1.0
    b1 = np.array([-3.0, -3.0], dtype=np.float32)
    W2 = np.zeros((len(classes), 2), dtype=np.float32)
    W2[ci['CD34_progenitor'], 0] = 1.5
    W2[ci['Treg'], 1] = 3.0
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
