import numpy as np


def build(features, classes):
    """Hand-set immune markers; no training, file access, or randomness."""
    idx = {g: i for i, g in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(cell, markers, scale=1.0):
        for gene, weight in markers.items():
            if gene in idx:
                W0[ci[cell], idx[gene]] += scale * weight

    add('B_cell', {
        'MS4A1': 2.0, 'CD79A': 2.0, 'CD79B': 1.1, 'CD19': 0.7,
        'BANK1': 0.6, 'CD74': 0.5, 'HLA-DRA': 0.2, 'PAX5': 0.4,
        'CD3D': -0.6, 'TRAC': -0.5, 'LYZ': -0.4, 'NKG7': -0.3,
    })
    b[ci['CD14_monocyte']] = -2.0
    add('CD14_monocyte', {
        'LYZ': 0.9, 'S100A8': 0.7, 'S100A9': 0.7, 'S100A12': 0.7,
        'FCN1': 1.0, 'CD14': 1.1, 'CTSS': 0.5, 'LST1': 0.8,
        'TYROBP': 0.7, 'FCER1G': 0.5, 'AIF1': 0.5, 'CST3': 0.3,
        'CD3D': -1.0, 'TRAC': -1.0, 'CD3E': -0.5,
        'NKG7': -0.7, 'GNLY': -0.8, 'KLRD1': -0.5, 'MS4A1': -0.5,
    })
    add('NK_cell', {
        'NKG7': 1.4, 'GNLY': 1.4, 'KLRD1': 1.1, 'KLRF1': 0.8,
        'NCR1': 0.7, 'NCAM1': 0.5, 'FCGR3A': 0.5, 'PRF1': 0.5,
        'GZMB': 0.5, 'GZMH': 0.3, 'XCL1': 0.4, 'XCL2': 0.4,
        'TYROBP': 0.3, 'FCER1G': 0.3,
        'CD3D': -1.0, 'CD3E': -0.7, 'TRAC': -1.0, 'CD8B': -0.8,
        'LYZ': -0.6, 'S100A9': -0.5, 'MS4A1': -0.5,
    })

    t_lineage = {
        'CD3D': 1.3, 'CD3E': 1.0, 'CD3G': 0.6, 'TRAC': 0.7,
        'TRBC1': 0.25, 'TRBC2': 0.25, 'LCK': 0.25,
        'LYZ': -0.5, 'TYROBP': -0.5, 'MS4A1': -0.5, 'CD79A': -0.5,
        'NKG7': -0.4, 'GNLY': -0.5, 'KLRD1': -0.3,
    }
    for cell in ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg'):
        add(cell, t_lineage)

    b[ci['CD4_memory_T']] = 0.5
    add('CD4_memory_T', {
        'IL7R': 0.6, 'S100A4': 0.8, 'ANXA1': 0.4, 'S100A6': 0.25,
        'GZMA': 0.25, 'GZMK': 0.4, 'AQP3': 0.7, 'KLRB1': 0.35,
        'IL32': 0.25, 'LGALS1': 0.2,
        'GPR183': 0.3, 'CD4': 0.35, 'CD8B': -0.9, 'CD8A': -0.3,
        'CCR7': -0.6, 'LEF1': -0.7, 'TCF7': -0.4, 'MAL': -0.35,
    })
    b[ci['CD4_naive_T']] = 0.8
    add('CD4_naive_T', {
        'CCR7': 0.7, 'LEF1': 0.9, 'TCF7': 0.5, 'MAL': 0.7,
        'LRRN3': 0.5, 'RCAN3': 0.3,
        'SELL': 0.25, 'NOSIP': 0.3, 'PIK3IP1': 0.2, 'CD4': 0.3,
        'IL7R': 0.1, 'S100A4': -0.4, 'ANXA1': -0.2,
        'GZMA': -0.3, 'GZMK': -0.3, 'CD8B': -1.0, 'CD8A': -0.5,
    })
    b[ci['CD8_naive_T']] = 0.5
    add('CD8_naive_T', {
        'CD8B': 3.0, 'CD8A': 2.2, 'CCR7': 0.4, 'LEF1': 0.4,
        'CTSW': 0.8, 'CCL5': 0.6, 'GZMM': 0.5, 'CST7': 0.3,
        'TCF7': 0.3, 'MAL': 0.25, 'SELL': 0.1,
        'CD4': -0.3, 'IL7R': -0.2,
    })
    b[ci['Treg']] = 5.0
    add('Treg', {
        'FOXP3': 4.5, 'IL2RA': 3.0, 'CTLA4': 2.8, 'IKZF2': 1.6,
        'TIGIT': 1.0, 'RTKN2': 1.6, 'TNFRSF18': 0.8,
        'TNFRSF4': 0.8, 'IKZF4': 0.8,
        'LRRC32': 0.3, 'ICOS': 0.3, 'CD4': 0.25,
        'IL7R': -0.8, 'CD8B': -0.8, 'CD8A': -0.4,
        'LYZ': -0.7, 'CD79A': -0.8, 'MS4A1': -0.8,
        'NKG7': -0.5, 'GNLY': -0.5,
    })

    # x - relu(x - cap) caps a marker's contribution without learning.
    # T-state markers saturate earlier than abundant lineage transcripts.
    caps = {g: 3.0 for g in (
        'CD4 CD8A CD8B CCR7 LEF1 TCF7 MAL SELL NOSIP PIK3IP1 IL7R '
        'S100A4 ANXA1 S100A6 GZMA GZMK AQP3 KLRB1 GPR183 '
        'FOXP3 IL2RA CTLA4 IKZF2 TIGIT RTKN2 TNFRSF18 LRRC32 ICOS '
        'IL32 LGALS1 LRRN3 RCAN3 CTSW CCL5'
    ).split()}
    caps.update({g: 5.0 for g in (
        'MS4A1 CD79A CD79B CD74 HLA-DRA LYZ S100A8 S100A9 S100A12 '
        'FCN1 CD14 CTSS LST1 TYROBP CST3 NKG7 GNLY KLRD1 KLRF1 '
        'FCGR3A PRF1 GZMB GZMH CD3D CD3E CD3G TRAC TRBC1 TRBC2'
    ).split()})
    caps.update({'S100A4': 4.5, 'IL7R': 4.5})
    capped = [(idx[g], cap) for g, cap in caps.items() if g in idx]
    W1 = np.zeros((len(capped) + 1, len(features)), dtype=np.float32)
    b1 = np.empty(len(capped) + 1, dtype=np.float32)
    W2 = np.zeros((len(classes), len(capped) + 1), dtype=np.float32)
    for j, (i, cap) in enumerate(capped):
        W1[j, i] = 1.0
        b1[j] = -cap
        W2[:, j] = -W0[:, i]
    # A regulatory prediction needs positive regulatory-marker evidence.
    j = len(capped)
    b1[j] = 1.5
    for gene, weight in {'FOXP3': 1.0, 'IL2RA': 1.0, 'CTLA4': 1.0,
                         'IKZF2': 0.7, 'RTKN2': 0.7, 'TIGIT': 0.4}.items():
        if gene in idx:
            W1[j, idx[gene]] = -weight
    W2[ci['Treg'], j] = -3.0
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
