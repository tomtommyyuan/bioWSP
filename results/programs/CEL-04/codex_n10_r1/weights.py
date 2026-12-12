"""Hand-specified immune lineage and T-cell state marker scores."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    w = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)

    def add(cell, genes, scale=1.0):
        for gene, value in genes.items():
            if gene in idx:
                w[ci[cell], idx[gene]] += scale * value

    add('B_cell', {
        'CD19': 1.3, 'MS4A1': 1.2, 'CD79A': 1.2, 'CD79B': 1.0,
        'CD22': 0.8, 'BANK1': 0.7, 'BLK': 0.7, 'PAX5': 0.8,
        'EBF1': 0.8, 'VPREB3': 0.8, 'TCL1A': 0.7, 'FCRLA': 0.7,
        'CD74': 0.35, 'HLA-DRA': 0.25, 'HLA-DPA1': 0.15,
        'CD37': 0.2, 'LYZ': -0.5, 'NKG7': -0.4, 'CD3D': -0.6,
        'CD3E': -0.6,
    })
    b[ci['B_cell']] = -1.0
    add('CD14_monocyte', {
        'CD14': 1.2, 'LYZ': 0.8, 'S100A8': 0.8, 'S100A9': 0.8,
        'S100A12': 0.7, 'FCN1': 0.9, 'CTSS': 0.4, 'LST1': 0.6,
        'TYROBP': 0.4, 'FCER1G': 0.3, 'AIF1': 0.5, 'LILRB1': 0.4,
        'LILRB2': 0.5, 'MS4A7': 0.4, 'CST3': 0.3, 'SERPINA1': 0.5,
        'MNDA': 0.5, 'VCAN': 0.6, 'CD3D': -0.6, 'CD3E': -0.6,
        'MS4A1': -0.5, 'CD34': -1.0, 'SPINK2': -0.8, 'MPO': -0.5,
        'ELANE': -0.5, 'PRSS57': -0.7,
    })
    b[ci['CD14_monocyte']] = -2.0
    add('CD34_progenitor', {
        'CD34': 2.0, 'SPINK2': 1.8, 'GATA2': 1.5, 'SOX4': 1.1,
        'KIT': 1.4, 'PROM1': 1.3, 'MEIS1': 1.0, 'HLF': 1.1,
        'AVP': 1.0, 'CRH': 1.0, 'PBX1': 0.6, 'TAL1': 0.7,
        'GFI1B': 0.7, 'NFE2': 0.5, 'MLLT3': 0.8, 'NPDC1': 0.5,
        'CYTL1': 0.6, 'EGFL7': 0.7, 'CDK6': 0.5,
        'MPO': 1.5, 'ELANE': 1.5, 'AZU1': 1.4, 'PRTN3': 1.4,
        'CTSG': 1.3, 'PRSS57': 1.8, 'DNTT': 1.3, 'IGLL1': 1.1,
        'VPREB1': 1.2, 'MME': 1.0, 'RAG1': 1.0, 'RAG2': 1.0,
        'FLT3': 1.0, 'SOCS2': 0.7, 'HOPX': 0.3,
        'GATA1': 1.4, 'KLF1': 1.0, 'ALAS2': 0.8, 'AHSP': 0.8,
        'GYPA': 0.8, 'HBD': 0.6, 'ITGA2B': 1.0, 'PF4': 0.5,
        'PPBP': 0.5, 'CPA3': 0.8, 'HDC': 0.8, 'MS4A2': 0.8,
        'MYB': 1.2, 'STMN1': 0.45, 'HMGB2': 0.35, 'TUBA1B': 0.25,
        'H2AFZ': 0.25, 'NUCB2': 0.5, 'LAPTM4B': 0.5, 'CDCA7': 0.5,
        'CSRP2': 0.7, 'MEST': 0.5, 'CD9': 0.5, 'CD164': 0.7,
        'CD3D': -0.6, 'CD3E': -0.6, 'MS4A1': -0.5,
        'NKG7': -0.5, 'CD14': -0.5,
    })
    # Primitive programs can coexist with abundant myeloid transcripts.
    w[ci['CD34_progenitor']] *= 1.5
    b[ci['CD34_progenitor']] = 1.0
    add('NK_cell', {
        'NCAM1': 1.1, 'NKG7': 1.1, 'GNLY': 1.2, 'PRF1': 0.7,
        'GZMB': 0.6, 'GZMH': 0.5, 'GZMA': 0.3, 'CST7': 0.4,
        'KLRD1': 1.0, 'KLRF1': 0.9, 'KLRC1': 0.7, 'KLRC2': 0.7,
        'KLRC3': 0.7, 'FCGR3A': 0.5, 'XCL1': 0.6, 'XCL2': 0.6,
        'SH2D1B': 0.8, 'FGFBP2': 0.8, 'S1PR5': 0.6, 'SPON2': 0.5,
        'TYROBP': 0.4, 'FCER1G': 0.3, 'IL2RB': 0.5, 'CCL5': 0.2,
        'CD3D': -1.0, 'CD3E': -1.0, 'CD3G': -0.6,
        'CD8B': -0.8, 'LYZ': -0.5, 'S100A9': -0.4,
    })
    b[ci['NK_cell']] = -2.0

    t_base = {
        'CD3D': 1.0, 'CD3E': 1.0, 'CD3G': 0.7, 'LCK': 0.5,
        'LAT': 0.3, 'TRAT1': 0.6, 'BCL11B': 0.5, 'CD2': 0.3,
        'CD5': 0.3, 'CD6': 0.3, 'THEMIS': 0.3,
        'LYZ': -0.6, 'S100A9': -0.4, 'CD79A': -0.6, 'MS4A1': -0.6,
        'SPINK2': -0.5, 'GNLY': -0.5,
    }
    for cell in ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg'):
        add(cell, t_base)
        b[ci[cell]] = 1.0

    naive = {
        'CCR7': 0.65, 'LEF1': 0.65, 'TCF7': 0.45, 'MAL': 0.5,
        'NOSIP': 0.25, 'PIK3IP1': 0.3, 'SELL': 0.25, 'LTB': 0.15,
        'BACH2': 0.2, 'SATB1': 0.15,
        'CAMK4': 0.25, 'SUSD3': 0.25, 'TSHZ2': 0.3, 'FOXP1': 0.2,
        'KLF2': 0.2, 'TXNIP': 0.1,
    }
    add('CD4_naive_T', naive)
    add('CD4_naive_T', {
        'IL7R': 0.2, 'CD4': 0.5, 'AQP3': 0.3, 'FHIT': 0.3,
        'S100A4': -0.4, 'S100A6': -0.2,
        'CCL5': -0.35, 'NKG7': -0.5, 'CD8A': -0.7, 'CD8B': -0.9,
        'IL2RA': -0.8, 'FOXP3': -0.8, 'CTLA4': -0.4,
    })
    b[ci['CD4_naive_T']] += 1.5
    add('CD8_naive_T', naive)
    add('CD8_naive_T', {
        'CD8A': 1.6, 'CD8B': 2.2, 'CD4': -0.7, 'IL7R': -0.1,
        'MAL': -0.4, 'CCL5': 0.3, 'NKG7': 0.2, 'NELL2': 0.5,
        'CTSW': 0.4, 'S100A4': -0.2, 'IL2RA': -0.7,
        'FOXP3': -0.8, 'CTLA4': -0.4,
    })
    b[ci['CD8_naive_T']] += 0.8
    add('CD4_memory_T', {
        'IL7R': 1.0, 'S100A4': 0.7, 'S100A6': 0.2,
        'S100A10': 0.15, 'ANXA1': 0.35, 'IL32': 0.1,
        'KLRB1': 0.7, 'CD44': 0.35, 'LGALS1': 0.2, 'AQP3': 0.3,
        'GPR183': 0.35, 'CD40LG': 0.45, 'CXCR3': 0.3, 'CCR6': 0.5,
        'LTB': 0.2,
        'ITGB1': 0.25, 'GZMK': 0.3, 'FAS': 0.3, 'CD4': 0.4,
        'CCR7': -0.2, 'LEF1': -0.4, 'TCF7': -0.2, 'MAL': -0.2,
        'CD8A': -0.7, 'CD8B': -0.9, 'IL2RA': -0.6,
        'FOXP3': -0.8, 'CTLA4': -0.5,
    })
    add('Treg', {
        'FOXP3': 4.0, 'IL2RA': 3.5, 'CTLA4': 3.0, 'TIGIT': 1.2,
        'IKZF2': 1.5, 'TNFRSF18': 1.3, 'TNFRSF4': 1.0,
        'RTKN2': 0.9, 'LAYN': 0.8, 'LRRC32': 0.8, 'DUSP4': 0.5,
        'RGS1': 0.15, 'RGS2': 0.2, 'RGS16': 0.3, 'LAIR2': 0.9,
        'CCR10': 0.6, 'FCRL3': 0.7, 'IKZF4': 0.6, 'PIM2': 0.7,
        'BATF': 0.3, 'IL1R2': 0.6, 'ENTPD1': 0.5, 'CCR8': 0.6,
        'CD4': 0.4, 'IL32': 0.55, 'S100A4': 0.3, 'S100A6': 0.1,
        'NDFIP1': 0.4, 'FAM129A': 0.4, 'LGALS1': 0.15, 'LTB': -0.2,
        'LGALS3': 0.2, 'FXYD5': 0.15, 'LEF1': -0.1,
        'IL7R': -0.6, 'CD8A': -0.7, 'CD8B': -0.9,
    })
    b[ci['Treg']] += 1.0

    # A detected marker matters more than its exact high abundance.  For these
    # genes replace x by min(x, 4), exactly using x - relu(x - 4).
    capped = '''CD19 MS4A1 CD79A CD79B CD74 HLA-DRA LYZ S100A8 S100A9
        S100A12 FCN1 CST3 SPINK2 SOX4 CD34 NKG7 GNLY PRF1 GZMB CCL5
        CD3D CD3E CD3G CD8A CD8B IL7R S100A4 S100A6 S100A10 IL32
        CCR7 LEF1 TCF7 MAL LTB IL2RA FOXP3 CTLA4 TIGIT IKZF2
        RGS1 LGALS1 ANXA1 NELL2'''.split()
    capped = [gene for gene in capped if gene in idx]
    w1 = np.zeros((len(capped), len(features)), dtype=np.float64)
    w2 = np.zeros((len(classes), len(capped)), dtype=np.float64)
    for h, gene in enumerate(capped):
        w1[h, idx[gene]] = 1.0
        w2[:, h] = -w[:, idx[gene]]
    b1 = np.full(len(capped), -4.0)
    for gene in ('IL7R', 'IL32'):
        b1[capped.index(gene)] = -6.0
    return {'W0': w, 'b': b, 'W1': w1,
            'b1': b1, 'W2': w2}
