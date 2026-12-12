import numpy as np


def build(features, classes):
    """Hand-written immune marker scores; no learned parameters or external inputs."""
    idx = {gene: i for i, gene in enumerate(features)}
    cls = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(name, markers):
        for gene, value in markers.items():
            if gene in idx:
                W0[cls[name], idx[gene]] += value

    add('B_cell', {
        'MS4A1': 0.95, 'CD79A': 0.8, 'CD79B': 0.6, 'CD19': 0.4,
        'CD22': 0.35, 'BANK1': 0.25, 'CD74': 0.15, 'HLA-DRA': 0.1,
        'CD3D': -0.4, 'CD3E': -0.4, 'TRAC': -0.3, 'LYZ': -0.3,
        'NKG7': -0.3,
        'TCL1A': 0.35, 'VPREB3': 0.4, 'BLK': 0.3, 'PAX5': 0.3,
        'FCRLA': 0.3,
    })
    b[cls['B_cell']] = -1.0
    add('CD14_monocyte', {
        'LYZ': 0.9, 'LST1': 0.6, 'S100A8': 0.7, 'S100A9': 0.6,
        'S100A12': 0.35, 'CD14': 0.55, 'FCN1': 0.5, 'CTSS': 0.2,
        'VCAN': 0.3, 'LGALS3': 0.15, 'AIF1': 0.15,
        'CD3D': -0.35, 'CD3E': -0.35, 'TRAC': -0.2,
    })
    b[cls['CD14_monocyte']] = -1.5
    add('NK_cell', {
        'NKG7': 0.7, 'GNLY': 0.7, 'KLRD1': 0.5, 'PRF1': 0.5,
        'GZMB': 0.4, 'CTSW': 0.3, 'KLRF1': 0.4, 'FGFBP2': 0.25,
        'FCGR3A': 0.3, 'TYROBP': 0.3, 'FCER1G': 0.4,
        'SPON2': 0.25, 'NCAM1': 0.3, 'NCR1': 0.35,
        'CD3D': -0.7, 'CD3E': -0.7, 'TRAC': -0.45, 'CD8B': -0.25,
        'LYZ': -0.3, 'S100A9': -0.3,
    })
    b[cls['NK_cell']] = -1.5

    t_cells = ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg')
    t_markers = {
        'CD3D': 0.8, 'CD3E': 0.6, 'CD3G': 0.25, 'TRAC': 0.6,
        'TRBC1': 0.25, 'TRBC2': 0.25, 'CD2': 0.15,
        'LST1': -0.35, 'TYROBP': -0.25, 'LYZ': -0.25,
        'CD79A': -0.4, 'MS4A1': -0.3,
    }
    for name in t_cells:
        add(name, t_markers)
    cd4_markers = {
        'CD4': 0.6, 'IL7R': 0.12, 'MAL': 0.1, 'AQP3': 0.1,
        'INPP4B': 0.1, 'CD8A': -0.7, 'CD8B': -1.0,
    }
    for name in ('CD4_memory_T', 'CD4_naive_T', 'Treg'):
        add(name, cd4_markers)

    add('CD4_naive_T', {
        'CCR7': 0.4, 'LEF1': 0.35, 'TCF7': 0.25, 'SELL': 0.3,
        'MAL': 0.2, 'NOSIP': 0.12, 'PIK3IP1': 0.1,
        'S100A4': -0.3, 'S100A6': -0.15, 'GZMK': -0.25, 'CCL5': -0.15,
        'BACH2': 0.15, 'CAMK4': 0.12, 'NELL2': 0.15,
        'TSHZ2': 0.15, 'TSPAN32': 0.1,
    })
    b[cls['CD4_naive_T']] = 0.3
    add('CD4_memory_T', {
        'IL7R': 0.4, 'S100A4': 0.4, 'S100A6': 0.2, 'AQP3': 0.25,
        'GPR183': 0.2, 'ANXA1': 0.2, 'GZMK': 0.15, 'CCL5': 0.1,
        'LEF1': -0.35, 'CCR7': -0.25, 'SELL': -0.15, 'TCF7': -0.1,
        'KLRB1': 0.2, 'RORA': 0.15, 'IL32': 0.1,
        'FAS': 0.1, 'CD40LG': 0.1,
    })
    b[cls['CD4_memory_T']] = -0.9
    # CD45RA protein also includes cytotoxic effector cells. CD8 identity has
    # priority over a requirement for a strictly naive transcriptional state.
    add('CD8_naive_T', {
        'CD8A': 1.3, 'CD8B': 1.6, 'CD4': -0.35, 'IL7R': -0.1,
        'AQP3': -0.15, 'MAL': -0.15, 'LEF1': 0.15, 'CCR7': 0.1,
        'TCF7': 0.1, 'CCL5': 0.5, 'GZMH': 0.3, 'NKG7': 0.15,
        'NELL2': 0.3, 'BACH2': 0.1, 'CAMK4': 0.1, 'TSPAN32': 0.1,
    })
    b[cls['CD8_naive_T']] = -0.5
    add('Treg', {
        'FOXP3': 2.0, 'IL2RA': 1.7, 'CTLA4': 1.5, 'IKZF2': 0.8,
        'TIGIT': 0.5, 'TNFRSF4': 0.4, 'TNFRSF18': 0.3,
        'RTKN2': 1.0, 'LAYN': 0.1, 'IL7R': -0.45,
        'IKZF4': 0.4, 'FCRL3': 0.25, 'IL1R2': 0.3,
        'LEF1': 0.25, 'CCR7': 0.25, 'SELL': 0.15, 'TCF7': 0.2,
        'CD40LG': -0.15,
    })
    b[cls['Treg']] = -0.3

    # x - relu(x - 3) caps marker evidence without discarding weak expression.
    # The same cap applies to positive and negative coefficients.
    capped = '''MS4A1 CD79A CD79B CD19 CD22 BANK1 CD74 HLA-DRA
        LYZ LST1 S100A8 S100A9 S100A12 CD14 FCN1 CTSS VCAN
        NKG7 GNLY KLRD1 PRF1 GZMB CTSW KLRF1 FGFBP2 FCGR3A TYROBP
        CD3D CD3E CD3G TRAC TRBC1 TRBC2 CD2 CD4 CD8A CD8B
        CCR7 LEF1 TCF7 SELL MAL IL7R S100A4 S100A6 AQP3 GPR183
        ANXA1 GZMK CCL5 FOXP3 IL2RA CTLA4 IKZF2 TIGIT TNFRSF4
        TNFRSF18 RTKN2'''.split()
    capped = [gene for gene in capped if gene in idx]
    W1 = np.zeros((len(capped) + 3, len(features)), dtype=np.float32)
    b1 = np.full(len(capped) + 3, -3.0, dtype=np.float32)
    W2 = np.zeros((len(classes), len(capped) + 3), dtype=np.float32)
    for h, gene in enumerate(capped):
        W1[h, idx[gene]] = 1.0
        # Abundant S100 transcripts need more range to distinguish memory
        # from naive T cells; both populations can express these genes.
        if gene in ('S100A4', 'S100A6'):
            b1[h] = -5.0
        W2[:, h] = -W0[:, idx[gene]]
    # Require some regulatory-program evidence even when IL7R drops out.
    h = len(capped)
    b1[h] = 1.0
    for gene, value in {'FOXP3': 1.0, 'IL2RA': 1.0, 'CTLA4': 1.0,
                        'RTKN2': 1.0, 'IKZF2': 0.5,
                        'TNFRSF4': 0.3}.items():
        if gene in idx:
            W1[h, idx[gene]] = -value
    W2[cls['Treg'], h] = -2.0
    # Prefer concordant surface-receptor and regulatory-identity programs.
    # A one-unit tolerance accommodates transcript dropout. A receptor-only
    # signal receives a larger penalty because activated non-Tregs share it.
    contrast = {'IL2RA': 1.0, 'CTLA4': 1.0, 'TIGIT': 0.5,
                'FOXP3': -1.0, 'RTKN2': -1.0, 'IKZF2': -0.5}
    for offset, sign, penalty in ((1, 1.0, -0.5), (2, -1.0, -0.25)):
        b1[h + offset] = -1.0
        for gene, value in contrast.items():
            if gene in idx:
                W1[h + offset, idx[gene]] = sign * value
        W2[cls['Treg'], h + offset] = penalty
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
