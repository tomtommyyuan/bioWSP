import numpy as np


def build(features, classes):
    """Hand-written PBMC marker scores; no learned parameters or data access."""
    idx = {gene: i for i, gene in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(name, markers, scale=1.0):
        for gene, coefficient in markers.items():
            if gene in idx:
                W0[ci[name], idx[gene]] += scale * coefficient

    add('B_cell', dict(CD79A=1.2, MS4A1=.9, CD79B=.7, CD19=.4,
                      BANK1=.5, CD22=.3, CD74=.35,
                      CD3D=-.35, LYZ=-.35, NKG7=-.4))
    add('B_cell', {'HLA-DRA': .4})
    add('CD14_monocyte', dict(LYZ=1., S100A9=.8, S100A8=.5, FCN1=.7,
                             CD14=.5, LST1=.6, CTSS=.45, TYROBP=.35,
                             CTSD=.2, VCAN=.3, CD3D=-.4, CD79A=-.35))
    add('NK_cell', dict(NKG7=1., GNLY=1., PRF1=.7, KLRD1=.7, GZMB=.6,
                       CTSW=.35, FCGR3A=.3, TYROBP=.25, CD3D=-.75,
                       CD3E=-.65, TRAC=-.6, LYZ=-.4, S100A9=-.3))
    t_lineage = dict(CD3D=.6, CD3E=.6, TRAC=.4, TRBC1=.25, TRBC2=.25,
                     LCK=.2, CD2=.15, CD79A=-.4, MS4A1=-.4, LYZ=-.4,
                     FCN1=-.5, GNLY=-.35, KLRD1=-.25)
    for name in ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg'):
        add(name, t_lineage)
    naive = dict(CCR7=.7, LEF1=.7, TCF7=.5, SELL=.4, MAL=.25,
                 NOSIP=.25, PIK3IP1=.15, S100A4=-.35, GZMK=-.2, CCL5=-.2)
    for name in ('CD8_naive_T', 'CD4_naive_T'):
        add(name, naive)
    add('CD4_naive_T', dict(CD4=.25, IL7R=.15, CD8B=-.8, CD8A=-.4))
    add('CD8_naive_T', dict(CD8B=1.3, CD8A=1., CD4=-.2, IL7R=-.2,
                           CCL5=.3, NKG7=.2))
    add('CD4_memory_T', dict(IL7R=.55, S100A4=.55, S100A6=.3,
                            ANXA1=.25, AQP3=.2, GZMK=.25, KLRB1=.25,
                            IL32=.15, CD44=.15, LEF1=-.25, CCR7=-.2,
                            TCF7=-.15, CD4=.25, CD8B=-.75, CD8A=-.3))
    add('Treg', dict(CD4=.3, FOXP3=2.3, IL2RA=2.4, CTLA4=1.35,
                     IKZF2=.8, RTKN2=.9, TIGIT=.6, TNFRSF18=.35,
                     TNFRSF4=.25, IKZF4=.25, DUSP4=.2, IL32=.15,
                     IL7R=-.35, CD8A=-.4, CD8B=-.8, CCR7=.25,
                     LEF1=.2, TCF7=.15, S100A4=.15, S100A6=.15))
    for name, bias in {'B_cell': -.25, 'CD14_monocyte': -1.5, 'NK_cell': -1.,
                       'CD4_memory_T': .7, 'CD8_naive_T': .5,
                       'CD4_naive_T': 1., 'Treg': 1.5}.items():
        b[ci[name]] = bias

    # A shared ReLU per marker implements min(x_g, cap): a single abundant
    # transcript should not outweigh several independent lineage markers.
    capped = '''CD79A MS4A1 CD79B CD19 BANK1 CD22 CD74 HLA-DRA
                LYZ S100A9 S100A8 FCN1 CD14 LST1 CTSS TYROBP CTSD VCAN
                NKG7 GNLY PRF1 KLRD1 GZMB CTSW FCGR3A
                CD3D CD3E TRAC TRBC1 TRBC2 CD8A CD8B CD4
                CCR7 LEF1 TCF7 SELL MAL NOSIP PIK3IP1 S100A4 GZMK CCL5
                IL7R S100A6 ANXA1 AQP3 KLRB1 IL32 CD44
                FOXP3 IL2RA CTLA4 IKZF2 RTKN2 TIGIT TNFRSF18 TNFRSF4
                IKZF4 DUSP4'''.split()
    capped = [g for g in capped if g in idx]
    W1 = np.zeros((len(capped), len(features)), dtype=np.float32)
    b1 = np.full(len(capped), -3., dtype=np.float32)
    W2 = np.zeros((len(classes), len(capped)), dtype=np.float32)
    for h, gene in enumerate(capped):
        W1[h, idx[gene]] = 1.
        W2[:, h] = -W0[:, idx[gene]]
    return dict(W0=W0, b=b, W1=W1, b1=b1, W2=W2)
