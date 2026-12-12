"""Manually specified PBMC marker model; no data-dependent parameters."""

import numpy as np


def build(features, classes):
    idx = {gene: i for i, gene in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(names, markers):
        for name in names:
            for gene, weight in markers.items():
                if gene in idx:
                    W0[ci[name], idx[gene]] += weight

    t_cells = ['CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg']
    cd4_cells = ['CD4_memory_T', 'CD4_naive_T', 'Treg']
    add(['B_cell'], {
        'MS4A1': 1.4, 'CD79A': 1.5, 'CD79B': 0.9, 'CD19': 0.5,
        'CD22': 0.5, 'BANK1': 0.7, 'CD74': 0.3, 'HLA-DRA': 0.2,
        'CD37': 0.2, 'CD3D': -0.5, 'CD3E': -0.5, 'LYZ': -0.3,
    })
    add(['CD14_monocyte'], {
        'LYZ': 0.7, 'S100A8': 0.45, 'S100A9': 0.45, 'S100A12': 0.35,
        'CD14': 0.9, 'FCN1': 0.8, 'VCAN': 0.6, 'CTSS': 0.35,
        'LST1': 0.55, 'TYROBP': 0.5, 'FCER1G': 0.5, 'LGALS3': 0.25,
        'CD3D': -0.5, 'CD3E': -0.5, 'MS4A1': -0.4,
    })
    add(['NK_cell'], {
        'GNLY': 1.0, 'NKG7': 0.8, 'KLRD1': 0.9, 'KLRF1': 0.6,
        'PRF1': 0.6, 'GZMB': 0.4, 'GZMH': 0.3, 'CTSW': 0.3,
        'FCER1G': 0.4, 'TYROBP': 0.4, 'FCGR3A': 0.3,
        'XCL1': 0.4, 'XCL2': 0.4, 'CD3D': -0.6, 'CD3E': -0.6,
        'TRAC': -0.4, 'CD8B': -0.7, 'LYZ': -0.35,
    })
    add(t_cells, {
        'CD3D': 0.8, 'CD3E': 0.8, 'CD3G': 0.6, 'TRAC': 0.7,
        'TRBC1': 0.35, 'TRBC2': 0.35, 'LCK': 0.3, 'LAT': 0.2,
        'CD247': 0.2, 'LTB': 0.15,
        'LYZ': -0.45, 'S100A9': -0.3, 'MS4A1': -0.5,
        'CD79A': -0.5, 'GNLY': -0.35, 'TYROBP': -0.3,
    })
    add(cd4_cells, {
        'CD4': 0.9, 'CD8A': -0.5, 'CD8B': -0.9, 'IL32': 0.15,
        'AQP3': 0.2,
    })
    naive = {
        'CCR7': 0.65, 'LEF1': 0.8, 'TCF7': 0.45, 'SELL': 0.35,
        'MAL': 0.6, 'NOSIP': 0.1, 'LRRN3': 0.3, 'PIK3IP1': 0.2,
        'TSHZ2': 0.2, 'S100A4': -0.35, 'ANXA1': -0.3,
        'KLRB1': -0.25, 'GPR183': -0.3,
    }
    add(['CD4_naive_T', 'CD8_naive_T'], naive)
    add(['CD4_naive_T'], {'IL32': -0.1})
    add(['CD8_naive_T'], {
        'CD8A': 1.1, 'CD8B': 1.7, 'CD4': -0.8,
        'CCL5': 0.15, 'NKG7': 0.1,
    })
    add(['CD4_memory_T'], {
        'IL7R': 0.5, 'S100A4': 0.6, 'ANXA1': 0.45,
        'GPR183': 0.6, 'KLRB1': 0.6, 'GZMK': 0.2,
        'CCR7': -0.3, 'LEF1': -0.7, 'TCF7': -0.35,
        'SELL': -0.25, 'MAL': -0.45,
    })
    add(['Treg'], {
        'FOXP3': 3.5, 'IL2RA': 2.8, 'CTLA4': 2.0, 'IKZF2': 1.2,
        'TIGIT': 0.9, 'RTKN2': 1.2, 'TNFRSF18': 0.7,
        'TNFRSF4': 0.5, 'CCR4': 0.3, 'LAYN': 0.4,
        'LGALS1': 0.2, 'IL7R': -0.5, 'CCR7': 0.35,
        'LEF1': 0.5, 'TCF7': 0.3, 'MAL': 0.4, 'S100A4': 0.2,
        'SELL': 0.15, 'LRRN3': 0.1, 'PIK3IP1': 0.1,
    })
    b[ci['CD4_memory_T']] = 2.0
    b[ci['CD4_naive_T']] = 1.0
    b[ci['Treg']] = 0.0

    # A ReLU correction caps each selected marker's contribution at 2.5.
    # This limits the influence of highly expressed or ambient transcripts.
    capped = '''MS4A1 CD79A CD79B CD74 HLA-DRA BANK1 LYZ S100A8 S100A9
        S100A12 CD14 FCN1 VCAN CTSS LST1 TYROBP FCER1G LGALS3 GNLY NKG7
        KLRD1 KLRF1 PRF1 GZMB GZMH CTSW FCGR3A CD3D CD3E CD3G TRAC
        TRBC1 TRBC2 LCK LAT CD247 LTB CD4 CD8A CD8B IL32 CCR7 LEF1 TCF7
        SELL MAL NOSIP LRRN3 PIK3IP1 S100A4 ANXA1 KLRB1 GPR183 AQP3 IL7R
        GZMK FOXP3 IL2RA CTLA4 IKZF2 TIGIT RTKN2 LGALS1 CCL5'''.split()
    capped = [gene for gene in capped if gene in idx]
    W1 = np.zeros((len(capped), len(features)), dtype=np.float32)
    b1 = np.full(len(capped), -2.5, dtype=np.float32)
    W2 = np.zeros((len(classes), len(capped)), dtype=np.float32)
    for h, gene in enumerate(capped):
        W1[h, idx[gene]] = 1.0
        W2[:, h] = -W0[:, idx[gene]]
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
