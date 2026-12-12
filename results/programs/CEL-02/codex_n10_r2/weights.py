"""Hand-written PBMC marker classifier; no data-dependent fitting."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    n = len(features)

    def signature(markers):
        out = np.zeros(n, dtype=np.float64)
        for gene, weight in markers.items():
            if gene in idx:
                out[idx[gene]] += weight
        return out

    b_cell = signature({
        'CD79A': 1.4, 'CD79B': 0.9, 'MS4A1': 1.1, 'CD19': 0.7,
        'BANK1': 0.5, 'CD22': 0.4, 'CD74': 0.2, 'HLA-DRA': 0.15,
        'TCL1A': 0.25, 'VPREB3': 0.5, 'CD37': 0.15,
        'CD3D': -0.6, 'CD3E': -0.6, 'TRAC': -0.4,
        'LYZ': -0.3, 'TYROBP': -0.4, 'NKG7': -0.2,
    })
    monocyte = signature({
        'LYZ': 0.8, 'S100A8': 0.65, 'S100A9': 0.65, 'CD14': 0.85,
        'FCN1': 0.7, 'VCAN': 0.4, 'S100A12': 0.4, 'LST1': 0.4,
        'CTSS': 0.3, 'AIF1': 0.25, 'LGALS3': 0.25, 'MS4A7': 0.2,
        'SERPINA1': 0.2, 'TYROBP': 0.35,
        'CD3D': -0.6, 'CD3E': -0.6, 'TRAC': -0.4,
        'CD79A': -0.5, 'MS4A1': -0.3, 'GNLY': -0.3,
    })
    nk_cell = signature({
        'NKG7': 1.4, 'GNLY': 1.0, 'KLRD1': 1.4, 'PRF1': 0.45,
        'GZMB': 0.35, 'GZMH': 0.25, 'FCER1G': 0.8, 'TYROBP': 0.8,
        'KLRF1': 0.8, 'FGFBP2': 0.5, 'SH2D1B': 0.5, 'CTSW': 0.25,
        'NCAM1': 1.2, 'IL2RB': 1.0, 'XCL1': 0.4, 'XCL2': 0.4,
        'KLRC1': 0.8, 'KLRC3': 0.4, 'GZMM': 0.4, 'FCGR3A': 0.4,
        'CD3D': -0.8, 'CD3E': -1.0, 'TRAC': -0.7, 'CD3G': -0.3,
        'CD8B': -0.5, 'LYZ': -0.1, 'S100A8': -0.1,
        'S100A9': -0.1, 'CD79A': -0.6,
    })
    t_cell = signature({
        'CD3D': 0.85, 'CD3E': 0.9, 'CD3G': 0.5, 'TRAC': 0.65,
        'TRBC1': 0.3, 'TRBC2': 0.3, 'LCK': 0.25, 'CD2': 0.2,
        'CD7': 0.15, 'LYZ': -0.45, 'S100A8': -0.25,
        'S100A9': -0.25, 'TYROBP': -0.5, 'FCER1G': -0.3,
        'CD79A': -0.6, 'MS4A1': -0.6, 'CD74': -0.15, 'GNLY': -0.15,
    })
    cd4 = signature({
        'CD4': 0.8, 'CD40LG': 0.3, 'CD8A': -0.6, 'CD8B': -1.0,
    })
    # Total-gene PTPRC does not resolve CD45RA versus CD45RO splice isoforms.
    # Use a coordinated differentiation program as the RNA proxy instead.
    naive_minus_memory = signature({
        'CCR7': 0.65, 'LEF1': 1.0, 'TCF7': 0.8, 'MAL': 0.5,
        'SELL': 0.3, 'NOSIP': 0.25, 'PIK3IP1': 0.25, 'FHIT': 0.2,
        'LRRN3': 0.5, 'S1PR1': 0.2, 'KLF2': 0.15,
        'BACH2': 0.25, 'SATB1': 0.2,
        'S100A4': -0.7, 'S100A6': -0.15, 'ANXA1': -0.45,
        'IL32': -0.15, 'GZMK': -0.45, 'KLRB1': -0.5,
        'AQP3': -0.6, 'IL7R': -0.3, 'GPR183': -0.45,
        'CD40LG': -0.5, 'CD44': -0.25,
    })
    regulatory = signature({
        'FOXP3': 3.5, 'IL2RA': 2.5, 'CTLA4': 2.2, 'IKZF2': 1.5,
        'RTKN2': 1.6, 'TIGIT': 0.7, 'TNFRSF18': 0.6,
        'TNFRSF4': 0.2, 'IKZF4': 0.2, 'LAIR2': 0.6,
        'CCR8': 0.6, 'LRRC32': 0.3, 'LAYN': 0.3,
        'IL7R': -0.7, 'CD40LG': -0.45,
    })
    cd8 = signature({
        'CD8A': 1.7, 'CD8B': 2.5, 'CD4': -0.5, 'CD40LG': -0.2,
        'NKG7': 0.2, 'CCL5': 0.3, 'GZMK': 0.15,
        'LINC02446': 0.9, 'CD7': 0.3, 'CTSW': 0.25,
    })

    rows = {
        'B_cell': (b_cell, -1.0),
        'CD14_monocyte': (monocyte, -3.0),
        'NK_cell': (nk_cell, 0.0),
        'CD4_memory_T': (t_cell + cd4 - 0.5 * naive_minus_memory, 1.2),
        'CD8_naive_T': (t_cell + cd8 + 0.15 * naive_minus_memory, -0.3),
        'CD4_naive_T': (t_cell + cd4 + 0.5 * naive_minus_memory, 1.0),
        'Treg': (t_cell + cd4 + regulatory - 0.5 * naive_minus_memory, -0.6),
    }
    W0 = np.stack([rows[c][0] for c in classes])
    b = np.array([rows[c][1] for c in classes], dtype=np.float64)

    # x - relu(x-cap) caps individual log-expression contributions, limiting
    # dominance by one abundant marker or a low-library-size observation.
    caps = {
        'CD79A': 3.0, 'CD79B': 3.0, 'MS4A1': 3.0, 'CD74': 3.0,
        'LYZ': 4.0, 'S100A8': 4.0, 'S100A9': 4.0,
        'NKG7': 3.0, 'GNLY': 3.0, 'TYROBP': 3.0, 'FCER1G': 3.0,
        'CD3D': 3.0, 'CD3E': 3.0, 'TRAC': 3.0,
        'CD4': 2.5, 'CD8A': 2.5, 'CD8B': 2.5,
        'CCR7': 2.5, 'LEF1': 2.5, 'TCF7': 2.5, 'MAL': 2.5,
        'SELL': 2.5, 'NOSIP': 2.5, 'PIK3IP1': 2.5,
        'S100A4': 3.0, 'S100A6': 3.0, 'ANXA1': 3.0,
        'IL32': 3.0, 'GZMK': 3.0, 'KLRB1': 3.0, 'IL7R': 3.0,
        'FOXP3': 2.5, 'IL2RA': 2.5, 'CTLA4': 2.5,
        'IKZF2': 2.5, 'RTKN2': 2.5, 'TIGIT': 2.5,
    }
    caps = [(gene, cap) for gene, cap in caps.items() if gene in idx]
    # Leave the differentiation axis linear so one additional ReLU can
    # implement the exact maximum of naive and memory T-cell scores.
    state_coefficients = {
        'B_cell': 0.0, 'CD14_monocyte': 0.0, 'NK_cell': 0.0,
        'CD4_memory_T': -0.5, 'CD8_naive_T': 0.15,
        'CD4_naive_T': 0.5, 'Treg': -0.5,
    }
    state_coefficients = np.array([state_coefficients[c] for c in classes])
    W1 = np.zeros((len(caps) + 1, n), dtype=np.float64)
    b1 = np.empty(len(caps) + 1, dtype=np.float64)
    W2 = np.zeros((len(classes), len(caps) + 1), dtype=np.float64)
    for unit, (gene, cap) in enumerate(caps):
        W1[unit, idx[gene]] = 1.0
        b1[unit] = -cap
        W2[:, unit] = -(W0[:, idx[gene]]
                       - state_coefficients * naive_minus_memory[idx[gene]])
    W1[-1] = naive_minus_memory
    b1[-1] = rows['CD4_naive_T'][1] - rows['CD4_memory_T'][1]
    W2[classes.index('Treg'), -1] = 1.0
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
