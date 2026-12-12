import numpy as np


def build(features, classes):
    """Hand-specified PBMC marker scores; no data access or learned parameters."""
    gene_index = {gene: i for i, gene in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    # A capped marker contributes min(x, cap). This prevents a single highly
    # abundant transcript from overwhelming evidence from several other genes.
    capped_genes = '''CD79A MS4A1 CD79B IGKC CD74 HLA-DRA LYZ S100A8
        S100A9 FCN1 CD14 LST1 CTSS GNLY NKG7 KLRD1 PRF1 GZMB CCL5
        CD3D CD3E TRAC TRBC1 TRBC2 CD8A CD8B CD4 CCR7 TCF7 LEF1
        SELL MAL IL7R S100A4 S100A6 ANXA1 AQP3 GPR183 KLRB1 RORA
        GZMK LGALS1 IL2RA FOXP3 CTLA4 IKZF2 TIGIT TNFRSF18 RTKN2
        TNFRSF4 CCR4 LAYN ICOS NELL2'''.split()
    capped_genes = [gene for gene in capped_genes if gene in gene_index]
    hidden_index = {gene: i for i, gene in enumerate(capped_genes)}
    H = len(capped_genes)
    W1 = np.zeros((H, len(features)), dtype=np.float32)
    b1 = np.full(H, -3.0, dtype=np.float32)
    W2 = np.zeros((len(classes), H), dtype=np.float32)
    for gene, h in hidden_index.items():
        W1[h, gene_index[gene]] = 1.0
        if gene in ('LYZ', 'S100A8', 'S100A9', 'GNLY', 'NKG7', 'IGKC'):
            b1[h] = -4.0

    def add(name, weights):
        row = class_index[name]
        for gene, weight in weights.items():
            if gene in gene_index:
                W0[row, gene_index[gene]] += weight
                if gene in hidden_index:
                    W2[row, hidden_index[gene]] -= weight

    add('B_cell', {
        'CD79A': 1.8, 'MS4A1': 1.6, 'CD79B': 1.0, 'CD19': 0.7,
        'CD22': 0.5, 'BANK1': 0.55, 'BLK': 0.35, 'PAX5': 0.35,
        'FCRL1': 0.35, 'IGKC': 0.4, 'IGHM': 0.25, 'IGHD': 0.25,
        'TCL1A': 0.35, 'CD74': 0.3, 'HLA-DRA': 0.2, 'CD37': 0.15,
        'IGLC1': 0.25, 'IGLC2': 0.25, 'IGLC3': 0.25,
        'CD3D': -0.45, 'LYZ': -0.35, 'NKG7': -0.25,
    })
    b[class_index['B_cell']] = -0.5
    add('CD14_monocyte', {
        'CD14': 1.2, 'LYZ': 0.9, 'S100A8': 0.65, 'S100A9': 0.75,
        'S100A12': 0.45, 'FCN1': 1.0, 'LST1': 0.5, 'CTSS': 0.4,
        'LGALS3': 0.4, 'VCAN': 0.5, 'MNDA': 0.35, 'SERPINA1': 0.3,
        'MS4A7': 0.25, 'AIF1': 0.25, 'CST3': 0.2, 'TYROBP': 0.25,
        'FCER1G': 0.15, 'CD3D': -0.5, 'TRAC': -0.35, 'MS4A1': -0.4,
        'GNLY': -0.35,
    })
    b[class_index['CD14_monocyte']] = -1.5
    add('NK_cell', {
        'GNLY': 1.3, 'NKG7': 1.1, 'KLRD1': 0.85, 'KLRF1': 0.65,
        'PRF1': 0.65, 'GZMB': 0.55, 'GZMH': 0.45, 'GZMA': 0.3,
        'CCL5': 0.25, 'CTSW': 0.3, 'CST7': 0.3, 'FGFBP2': 0.45,
        'XCL1': 0.4, 'XCL2': 0.4, 'FCGR3A': 0.35, 'NCAM1': 0.5,
        'CD3D': -0.7, 'CD3E': -0.6, 'TRAC': -0.5, 'CD79A': -0.4,
        'S100A9': -0.45, 'LYZ': -0.25, 'CD8B': -0.4,
    })
    b[class_index['NK_cell']] = -2.0

    t_classes = ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg')
    t_lineage = {
        'CD3D': 0.9, 'CD3E': 0.9, 'CD3G': 0.35, 'TRAC': 0.65,
        'TRBC1': 0.35, 'TRBC2': 0.35, 'LCK': 0.25, 'LAT': 0.15,
        'CD2': 0.2, 'IL32': 0.2, 'BCL11B': 0.25,
        'LYZ': -0.3, 'S100A9': -0.3, 'CD79A': -0.5,
        'MS4A1': -0.5, 'GNLY': -0.3,
    }
    for name in t_classes:
        add(name, t_lineage)

    naive = {
        'CCR7': 0.55, 'TCF7': 0.65, 'LEF1': 0.65, 'SELL': 0.3,
        'MAL': 0.35, 'NOSIP': 0.1, 'PIK3IP1': 0.2, 'LTB': 0.15,
        'NELL2': 0.15, 'TXNIP': 0.1,
    }
    add('CD4_naive_T', naive)
    add('CD8_naive_T', naive)
    add('CD4_naive_T', {
        'CD4': 0.6, 'IL7R': 0.3, 'AQP3': 0.1, 'CD40LG': 0.15,
        'CD8A': -0.6, 'CD8B': -1.0,
    })
    b[class_index['CD4_naive_T']] = -0.2
    add('CD8_naive_T', {
        'CD8A': 1.2, 'CD8B': 1.8, 'CD4': -0.5, 'IL7R': -0.15,
        'NELL2': 0.3, 'NKG7': 0.3, 'CCL5': 0.3, 'CTSW': 0.2,
        'GZMA': 0.15,
    })
    b[class_index['CD8_naive_T']] = -1.0
    add('CD4_memory_T', {
        'S100A4': 0.65, 'S100A6': 0.2, 'ANXA1': 0.4,
        'IL7R': 0.6, 'AQP3': 0.4, 'GPR183': 0.25, 'KLRB1': 0.35,
        'RORA': 0.25, 'GZMK': 0.25, 'LGALS1': 0.15,
        'CD4': 0.35, 'CD40LG': 0.2, 'CD8A': -0.7, 'CD8B': -1.1,
    })
    b[class_index['CD4_memory_T']] = 0.5
    add('Treg', {
        'IL2RA': 2.2, 'FOXP3': 3.2, 'CTLA4': 1.0, 'IKZF2': 1.0,
        'TIGIT': 0.35, 'TNFRSF18': 0.6, 'RTKN2': 1.2, 'TNFRSF4': 0.2,
        'IKZF4': 0.5, 'LRRC32': 0.4, 'LAIR2': 0.7, 'ENTPD1': 0.3,
        'CCR4': 0.1, 'LAYN': 0.3, 'ICOS': 0.15, 'CD4': 0.45,
        'IL7R': -0.2, 'LEF1': 0.3, 'TCF7': 0.3, 'SELL': 0.2,
        'CCR7': 0.25, 'MAL': 0.2, 'PIK3IP1': 0.1, 'LTB': 0.1,
        'NOSIP': 0.05, 'NELL2': 0.1, 'TXNIP': 0.05,
        'S100A4': 0.4, 'ANXA1': 0.15, 'CD8A': -0.6, 'CD8B': -0.9,
    })
    b[class_index['Treg']] = 0.2
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
