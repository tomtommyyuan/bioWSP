import numpy as np


MODEL_VERSION = 'v10'


def build(features, classes):
    """Hand-specified, saturating RNA marker scores; no fitted parameters."""
    idx = {g: i for i, g in enumerate(features)}
    cls = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(c, markers, scale=1.0):
        for gene, value in markers.items():
            if gene in idx:
                W0[cls[c], idx[gene]] += scale * value

    # Surface-lineage identity is supported by several independent transcripts.
    add('B_cell', {
        'MS4A1': 1.8, 'CD79A': 1.8, 'CD79B': 1.1, 'CD19': 0.8,
        'CD22': 0.7, 'BANK1': 0.6, 'FCRLA': 0.5, 'VPREB3': 0.5,
        'CD74': 0.25, 'HLA-DRA': 0.2, 'CD37': 0.15,
        'CD3D': -0.6, 'CD3E': -0.6, 'LYZ': -0.4, 'NKG7': -0.3,
    })
    add('CD14_monocyte', {
        'CD14': 1.1, 'LYZ': 1.0, 'S100A8': 0.7, 'S100A9': 0.7,
        'S100A12': 0.4, 'FCN1': 0.7, 'VCAN': 0.5, 'CTSS': 0.35,
        'LST1': 0.6, 'TYROBP': 0.4, 'FCER1G': 0.35, 'AIF1': 0.3,
        'CSF1R': 0.3, 'LGALS3': 0.25, 'CD3D': -0.6, 'CD3E': -0.6,
        'CD79A': -0.4, 'MS4A1': -0.4,
    })
    add('NK_cell', {
        'NKG7': 1.1, 'GNLY': 1.2, 'KLRD1': 1.2, 'KLRF1': 0.7,
        'PRF1': 0.6, 'GZMB': 0.4, 'CTSW': 0.3, 'FCGR3A': 0.3,
        'KLRC1': 0.4, 'KLRC2': 0.3, 'XCL1': 0.3, 'XCL2': 0.3,
        'NCAM1': 0.4, 'CD3D': -0.8, 'CD3E': -0.8, 'CD3G': -0.4,
        'FCER1G': 0.8, 'TYROBP': 0.6, 'IL2RB': 0.5,
        'TRAC': -0.4, 'CD8B': -0.7, 'LYZ': -0.5, 'CD14': -0.6,
        'CD79A': -0.5, 'MS4A1': -0.5,
    })

    t_classes = ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg')
    t_lineage = {
        'CD3D': 1.1, 'CD3E': 1.1, 'CD3G': 0.5, 'TRAC': 0.65,
        'TRBC1': 0.35, 'TRBC2': 0.35, 'LCK': 0.25, 'LAT': 0.2,
        'LYZ': -0.5, 'LST1': -0.4, 'CD14': -0.5,
        'CD79A': -0.5, 'MS4A1': -0.5, 'GNLY': -0.3, 'KLRD1': -0.35,
    }
    for c in t_classes:
        add(c, t_lineage)

    naive = {
        'CCR7': 0.85, 'LEF1': 0.85, 'TCF7': 0.6, 'MAL': 0.65,
        'SELL': 0.35, 'NOSIP': 0.15, 'LTB': 0.15, 'PIK3IP1': 0.25,
        'BACH2': 0.15, 'SATB1': 0.15,
    }
    add('CD4_naive_T', naive)
    add('CD4_naive_T', {
        'CD4': 0.65, 'IL7R': 0.3, 'CD8A': -0.7, 'CD8B': -1.2,
        'S100A4': -0.3, 'ANXA1': -0.3, 'GZMK': -0.4, 'CCL5': -0.3,
        'FOXP3': -1.0, 'IL2RA': -0.65, 'CTLA4': -0.6,
    })
    # The protein CD45RA gate can also admit CD8 effector cells; CD8 identity
    # therefore carries more weight than an exclusively naive RNA state.
    add('CD8_naive_T', naive, 0.65)
    add('CD8_naive_T', {
        'CD8A': 2.0, 'CD8B': 2.6, 'CD4': -0.6, 'IL7R': -0.1,
        'CTSW': 0.2, 'CCL5': 0.2, 'NKG7': 0.15, 'FOXP3': -0.8,
        'IL2RA': -0.4, 'CTLA4': -0.4,
    })
    add('CD4_memory_T', {
        'CD4': 0.65, 'IL7R': 0.65, 'S100A4': 0.85, 'ANXA1': 0.5,
        'S100A6': 0.1, 'GPR183': 0.5, 'AQP3': 0.4, 'KLRB1': 0.5,
        'CCR6': 0.35, 'RORA': 0.2, 'IL32': 0.15, 'GZMK': 0.15,
        'LEF1': -0.3, 'MAL': -0.25, 'TCF7': -0.15, 'CCR7': -0.1,
        'CD8A': -0.75, 'CD8B': -1.2,
        'FOXP3': -0.9, 'IL2RA': -0.5, 'CTLA4': -0.5,
    })
    # Resting regulatory cells retain part of the naive T-cell program.
    add('Treg', naive, 0.45)
    add('Treg', {
        'CD4': 0.55, 'FOXP3': 3.5, 'IL2RA': 2.4, 'CTLA4': 1.8,
        'IKZF2': 1.3, 'IKZF4': 0.35, 'TIGIT': 0.6, 'RTKN2': 1.0,
        'TNFRSF4': 0.6, 'TNFRSF18': 0.45, 'LRRC32': 0.35,
        'LAYN': 0.3, 'S100A4': 0.3, 'IL32': 0.15,
        'IL7R': -0.65, 'CD8A': -0.8, 'CD8B': -1.3,
    })
    for c, bias in {
        'B_cell': -0.5, 'CD14_monocyte': -0.5, 'NK_cell': -0.5,
        'CD4_memory_T': 0.2, 'CD8_naive_T': -0.5,
        'CD4_naive_T': 0.7, 'Treg': -0.4,
    }.items():
        b[cls[c]] = bias

    # A single very abundant marker should not outweigh a coherent marker
    # panel. x - relu(x-cap) is precisely min(x, cap) for the nonnegative input.
    capped = '''MS4A1 CD79A CD79B CD74 HLA-DRA CD14 LYZ S100A8 S100A9
        FCN1 LST1 TYROBP FCER1G NKG7 GNLY KLRD1 PRF1 GZMB CTSW FCGR3A
        CD3D CD3E CD3G TRAC TRBC1 TRBC2 CD8A CD8B CD4 CCR7 LEF1 TCF7
        MAL SELL NOSIP LTB PIK3IP1 IL7R S100A4 ANXA1 S100A6 GPR183 AQP3
        KLRB1 IL32 GZMK CCL5 FOXP3 IL2RA CTLA4 IKZF2 IKZF4 TIGIT RTKN2
        TNFRSF4 TNFRSF18 LRRC32 LAYN S100A12 VCAN CTSS BANK1'''.split()
    capped = [g for g in capped if g in idx]
    W1 = np.zeros((len(capped), len(features)), dtype=np.float32)
    b1 = np.full(len(capped), -2.5, dtype=np.float32)
    W2 = np.zeros((len(classes), len(capped)), dtype=np.float32)
    for h, gene in enumerate(capped):
        j = idx[gene]
        W1[h, j] = 1.0
        W2[:, h] = -W0[:, j]
        # S100A4 is abundant in memory T cells; retain its wider dynamic range.
        if gene == 'S100A4':
            b1[h] = -4.0
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
