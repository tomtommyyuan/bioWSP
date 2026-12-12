import numpy as np


def build(features, classes):
    """Hand-specified marker evidence; no data access, randomness, or fitting."""
    idx = {gene: i for i, gene in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(name, markers):
        for gene, value in markers.items():
            if gene in idx:
                W0[ci[name], idx[gene]] += value

    add('B_cell', {
        'CD79A': 2.0, 'CD79B': 1.3, 'MS4A1': 1.7, 'CD19': 0.6,
        'CD22': 0.4, 'BANK1': 0.4, 'PAX5': 0.4, 'CD37': 0.2,
        'CD74': 0.1, 'IGHM': 0.3, 'IGHD': 0.4, 'TCL1A': 0.5,
        'VPREB3': 0.8, 'CD72': 0.6,
        'CD3D': -0.8, 'CD3E': -0.8, 'TRAC': -0.5,
        'LYZ': -0.5, 'NKG7': -0.4,
    })
    b[ci['B_cell']] = 0.0
    add('CD14_monocyte', {
        'LYZ': 1.3, 'S100A8': 0.65, 'S100A9': 0.65, 'CD14': 0.9,
        'FCN1': 0.8, 'CTSS': 0.35, 'LST1': 0.3, 'S100A12': 0.25,
        'VCAN': 0.35, 'AIF1': 0.15, 'CST3': 0.2,
        'CD3D': -0.8, 'CD3E': -0.8, 'TRAC': -0.4,
        'CD79A': -0.7, 'MS4A1': -0.4, 'GNLY': -0.5,
        'NKG7': -0.4, 'KLRD1': -0.6,
    })
    b[ci['CD14_monocyte']] = -3.0
    add('NK_cell', {
        'GNLY': 1.4, 'NKG7': 1.3, 'KLRD1': 1.2, 'PRF1': 0.8,
        'GZMB': 0.4, 'CTSW': 0.3, 'FCER1G': 0.5, 'TYROBP': 0.45,
        'KLRF1': 0.5, 'NCAM1': 0.8, 'XCL1': 0.25, 'XCL2': 0.25,
        'IL2RB': 0.6, 'GZMA': 0.25, 'CCL5': 0.15, 'KLRC1': 0.4,
        'SPON2': 0.3, 'FCGR3A': 0.4, 'SH2D1B': 0.8, 'S1PR5': 0.4,
        'CD3D': -1.3, 'CD3E': -1.3, 'TRAC': -1.1, 'CD8B': -0.3,
        'CD79A': -0.7, 'MS4A1': -0.4, 'CD14': -0.5,
    })
    b[ci['NK_cell']] = -0.5

    # Shared T-cell evidence cancels when comparing the four T-cell states.
    t_names = ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg')
    for name in t_names:
        add(name, {
            'CD3D': 0.8, 'CD3E': 0.8, 'TRAC': 0.6, 'CD3G': 0.2,
            'TRBC1': 0.2, 'TRBC2': 0.2, 'LCK': 0.25, 'LAT': 0.15,
            'CD2': 0.1, 'LYZ': -0.6, 'S100A8': -0.2, 'S100A9': -0.2,
            'CD79A': -0.8, 'MS4A1': -0.4, 'GNLY': -0.4, 'KLRD1': -0.3,
        })
    add('CD4_memory_T', {
        'IL7R': 0.65, 'S100A4': 0.5, 'S100A6': 0.15, 'ANXA1': 0.45,
        'CD4': 0.45, 'IL32': 0.2, 'AQP3': 0.4, 'GPR183': 0.35,
        'KLRB1': 0.65, 'GZMK': 0.3, 'RORA': 0.3, 'ANXA2': 0.15,
        'S100A11': 0.15, 'ITGB1': 0.15,
        'S100A10': 0.1, 'CCR7': -0.4, 'LEF1': -0.5, 'TCF7': -0.2,
        'MAL': -0.4, 'NOSIP': -0.1, 'CD8A': -0.5, 'CD8B': -0.9,
        'FOXP3': -1.0, 'IL2RA': -0.5, 'CTLA4': -0.3,
    })
    b[ci['CD4_memory_T']] = 0.8
    naive = {
        'LEF1': 0.8, 'CCR7': 0.55, 'TCF7': 0.35, 'MAL': 0.5,
        'NOSIP': 0.15, 'SELL': 0.2, 'PIK3IP1': 0.2,
        'LDHB': 0.2, 'FHIT': 0.25, 'BACH2': 0.2, 'TSHZ2': 0.3,
        'NELL2': 0.15,
        'S100A4': -0.25, 'ANXA1': -0.25,
    }
    add('CD4_naive_T', naive)
    add('CD4_naive_T', {'CD4': 0.6, 'IL7R': 0.1, 'CD8A': -0.7, 'CD8B': -1.2})
    b[ci['CD4_naive_T']] = 0.8
    add('CD8_naive_T', naive)
    add('CD8_naive_T', {
        'CCR7': -0.15, 'TCF7': -0.05, 'MAL': -0.3, 'ANXA1': 0.05,
        'CD8A': 3.0, 'CD8B': 4.0, 'CD4': -0.6, 'IL7R': -0.2,
        'CCL5': 0.4, 'NKG7': 0.35, 'CTSW': 0.5, 'GZMK': 0.3,
        'NELL2': 0.2, 'LINC02446': 0.5, 'LINC01871': 0.4,
        'S100A4': 0.25, 'GZMA': 0.4, 'CST7': 0.3,
    })
    b[ci['CD8_naive_T']] = -1.0
    add('Treg', {
        'FOXP3': 7.0, 'IL2RA': 5.0, 'CTLA4': 3.0, 'IKZF2': 2.2,
        'TIGIT': 1.0, 'RTKN2': 2.0, 'TNFRSF18': 1.0, 'TNFRSF4': 0.6,
        'LRRC32': 0.3, 'LAIR2': 0.5, 'DUSP4': 0.4, 'BATF': 0.2,
        'MAF': 0.1, 'IL7R': -1.1, 'LEF1': -0.2, 'S100A4': 0.35,
        'CD4': 0.5, 'CD8A': -0.7, 'CD8B': -1.2, 'IL32': 1.0,
        'LGALS1': 0.55,
        'PIM2': 0.5, 'IKZF4': 0.6, 'CCR4': 0.3, 'FCRL3': 0.6,
        'ITM2A': 0.2,
    })
    b[ci['Treg']] = -2.0

    # Each unit subtracts the excess above a fixed log-expression cap:
    # a*x - a*relu(x-3) = a*min(x,3), for nonnegative RNA inputs.
    # This prevents a single abundant transcript from dominating a panel.
    capped = '''CD79A CD79B MS4A1 CD19 CD22 BANK1 CD74 CD37
        LYZ S100A8 S100A9 CD14 FCN1 CTSS LST1 S100A12 VCAN CST3
        GNLY NKG7 KLRD1 PRF1 GZMB CTSW FCER1G TYROBP
        CD3D CD3E TRAC CD3G TRBC1 TRBC2
        IL7R S100A4 S100A6 ANXA1 CD4 IL32 AQP3 S100A10
        CCR7 LEF1 TCF7 MAL NOSIP SELL PIK3IP1 CD8A CD8B
        FOXP3 IL2RA CTLA4 IKZF2 TIGIT RTKN2 DUSP4'''.split()
    capped = [gene for gene in capped if gene in idx]
    W1 = np.zeros((len(capped) + 2, len(features)), dtype=np.float32)
    b1 = np.full(len(capped) + 2, -3.0, dtype=np.float32)
    W2 = np.zeros((len(classes), len(capped) + 2), dtype=np.float32)
    for h, gene in enumerate(capped):
        W1[h, idx[gene]] = 1.0
        W2[:, h] = -W0[:, idx[gene]]
        if gene in ('S100A4', 'CCR7', 'LEF1', 'TCF7', 'MAL', 'IL7R'):
            b1[h] = -4.5
        elif gene == 'IL32':
            b1[h] = -5.0

    # Protein CD25-high / CD127-low motivates an extra regulatory signal
    # when IL2RA RNA is present without much IL7R RNA.
    h = len(capped)
    for gene, value in {'IL2RA': 1.0, 'IL7R': -0.75}.items():
        if gene in idx:
            W1[h, idx[gene]] = value
    b1[h] = -0.25
    W2[ci['Treg'], h] = 3.0

    # NELL2 and cytotoxic genes alone are weaker evidence than CD8 itself.
    h += 1
    for gene in ('CD8A', 'CD8B'):
        if gene in idx:
            W1[h, idx[gene]] = -1.0
    b1[h] = 1.0
    W2[ci['CD8_naive_T'], h] = 0.0
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
