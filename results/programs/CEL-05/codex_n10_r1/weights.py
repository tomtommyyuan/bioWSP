"""Hand-written PBMC classifier; no learned parameters or data access."""
import numpy as np


def build(features, classes):
    """Construct deterministic, hand-specified RNA lineage and subtype scores."""
    idx = {g: i for i, g in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    W = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(names, genes, scale=1.0):
        if isinstance(names, str):
            names = [names]
        for name in names:
            for gene, weight in genes.items():
                if gene in idx:
                    W[ci[name], idx[gene]] += scale * weight

    def bias(name, value):
        b[ci[name]] = value

    bs = ['B_naive', 'B_memory']
    add(bs, dict(MS4A1=1.0, CD79A=1.0, CD79B=.7, CD19=.5, CD22=.45,
                 CD37=.25, CD74=.3, BANK1=.35, BLK=.3,
                 CD3D=-.5, LST1=-.5, NKG7=-.35))
    add('B_naive', dict(TCL1A=1.35, IGHD=.9, IGHM=.25, FCER2=.55,
                       IL4R=.35, YBX3=.25, CD24=.25, CD27=-.3,
                       TNFRSF13B=-.3, AIM2=-.2))
    add('B_memory', dict(TCL1A=-.8, IGHD=-.45, CD27=.6, TNFRSF13B=.8,
                        AIM2=.55, CD82=.3, FCRL5=.4, IGHG1=.3,
                        IGHG2=.3, IGHG3=.3, IGHA1=.3, IGHA2=.3))
    bias('B_naive', -.3)
    bias('B_memory', .4)

    monos = ['CD14_monocyte', 'CD16_monocyte']
    add(monos, dict(LYZ=.75, LST1=.55, TYROBP=.4, FCER1G=.35, CTSS=.35,
                    AIF1=.3, SPI1=.25, LILRB1=.2, CD3D=-.5, CD79A=-.4,
                    MS4A1=-.4, GNLY=-.3))
    add('CD14_monocyte', dict(S100A8=.65, S100A9=.55, S100A12=.5, CD14=.8,
                             VCAN=.6, FCN1=.65, MNDA=.3, CTSD=.2, FPR1=.3,
                             FCGR3A=-.35, CDKN1C=-.4, CD1C=-.5, FCER1A=-.5))
    add('CD16_monocyte', dict(FCGR3A=1.15, MS4A7=.7, CDKN1C=1.0, TCF7L2=.65,
                             LILRA1=.5, RHOC=.3, IFITM3=.2, C1QA=.25,
                             C1QB=.25, SIGLEC10=.4, CX3CR1=.3,
                             S100A8=-.65, S100A9=-.5, S100A12=-.4, VCAN=-.4))
    add('cDC2', dict(LYZ=.55, CST3=.3, CTSS=.35, AIF1=.15, SPI1=.2,
                    CD1C=1.5, FCER1A=1.5, CLEC10A=1.0, CD1E=.7, IRF4=.3,
                    LST1=-.4, S100A8=-.35, S100A9=-.35, FCGR3A=-.3,
                    CD3D=-.5, CD79A=-.4, MS4A1=-.4, NKG7=-.4))
    add('cDC2', {'HLA-DRA': .35, 'HLA-DPA1': .25, 'HLA-DPB1': .25})
    bias('cDC2', -.8)
    add('pDC', dict(IL3RA=1.3, TCF4=.8, LILRA4=1.5, CLEC4C=1.5,
                   GZMB=.5, JCHAIN=.7, IRF7=.5, PLD4=.6, SERPINF1=.9,
                   GPR183=.2, SPIB=.3, ITM2C=.25, CST3=.3,
                   NKG7=-.7, GNLY=-.3, CD3D=-.5, LST1=-.4))
    add('pDC', {'HLA-DRA': .25})
    bias('pDC', -1.0)

    nks = ['NK_CD56dim', 'NK_CD56bright']
    add(nks, dict(NKG7=.9, GNLY=.65, KLRD1=.7, KLRF1=.55, PRF1=.4,
                  CTSW=.35, FCER1G=.4, TYROBP=.35, CD247=.3, IL2RB=.3,
                  XCL2=.15, CD3D=-.8, CD3E=-.8, CD3G=-.45,
                  TRAC=-.4, CD8B=-.6, LST1=-.3, MS4A1=-.4))
    add('NK_CD56dim', dict(FCGR3A=.65, FGFBP2=.65, GZMB=.35, GZMH=.3,
                          SPON2=.35, S1PR5=.35, XCL1=-.2, KLRC1=-.1, IL7R=-.3))
    add('NK_CD56bright', dict(XCL1=.9, XCL2=.55, NCAM1=.65, KLRC1=.55,
                             GZMK=.65, CD7=.2, TCF7=.4, KIT=.5, SELL=.3,
                             FCGR3A=-.7, FGFBP2=-.65, GZMB=-.25,
                             SPON2=-.3, S1PR5=-.3))
    bias('NK_CD56bright', -.3)

    ts = ['CD4_naive_T', 'CD4_TCM', 'CD4_TEM', 'Treg', 'CD8_naive_T',
          'CD8_TEM', 'MAIT', 'gamma_delta_T']
    add(ts, dict(CD3D=.9, CD3E=.8, CD3G=.55, TRAC=.65, TRBC1=.35,
                 TRBC2=.35, CD247=.2, LCK=.2, CD2=.15, CD7=.15,
                 LST1=-.6, MS4A1=-.5, CD79A=-.4, FCER1G=-.35, TYROBP=-.4))
    cd4s = ['CD4_naive_T', 'CD4_TCM', 'CD4_TEM', 'Treg']
    add(cd4s, dict(CD4=.85, CD8A=-.65, CD8B=-.95))
    add(['CD8_naive_T', 'CD8_TEM'], dict(CD8A=1.0, CD8B=1.5, CD4=-.5))
    naive = dict(CCR7=.75, LEF1=.75, TCF7=.6, SELL=.4, MAL=.5,
                 NOSIP=.3, PIK3IP1=.35, LRRN3=.4, FHIT=.3,
                 AQP3=.2, IL7R=.15, S100A4=-.35, GZMK=-.4, CCL5=-.35,
                 NKG7=-.3, GZMA=-.25, PRF1=-.2)
    add(['CD4_naive_T', 'CD8_naive_T'], naive)
    add('CD8_naive_T', dict(IL7R=-.1))
    add('CD4_TCM', dict(IL7R=.7, LTB=.3, AQP3=.4, CCR7=.45, SELL=.25,
                       TCF7=.2, LEF1=.05, MAL=.05, S100A4=.45,
                       ANXA1=.25, IL32=.25, GPR183=.25, CD27=.2,
                       CCL5=-.35, NKG7=-.25, FGFBP2=-.3, GZMB=-.3))
    bias('CD4_TCM', -.2)
    add('CD4_TEM', dict(IL7R=.5, S100A4=.5, ANXA1=.45, GZMK=.65,
                       GZMA=.35, CCL5=.35, NKG7=.1, IL32=.3, KLRB1=.2,
                       CXCR6=.35, RORA=.3, CCR7=-.5, LEF1=-.55,
                       TCF7=-.3, MAL=-.25))
    bias('CD4_TEM', -.3)
    add('Treg', dict(FOXP3=2.0, IL2RA=1.25, CTLA4=1.1, IKZF2=.75,
                    TIGIT=.5, TNFRSF18=.8, TNFRSF4=.55, RTKN2=.6,
                    LAIR2=.5, IL7R=-.35, CCL5=-.3, NKG7=-.35))
    bias('Treg', -1.5)
    add('CD8_TEM', dict(CCL5=.65, NKG7=.45, GZMK=.55, GZMA=.4, CTSW=.3,
                       GZMB=.25, GZMH=.3, PRF1=.3, LINC02446=.45,
                       HOPX=.35, CCL4=.15, CCR7=-.4, LEF1=-.5,
                       TCF7=-.3, TRDC=-.5, TRGC1=-.5, TRGC2=-.5))
    bias('CD8_TEM', -.5)
    add('MAIT', {'SLC4A10': 1.5, 'TRAV1-2': 1.6, 'KLRB1': .7,
                 'ZBTB16': .7, 'IL18RAP': .65, 'IL18R1': .65, 'RORA': .35,
                 'CCR6': .45, 'DPP4': .4, 'GZMK': .5, 'GZMA': .3,
                 'NKG7': .2, 'CCL5': .25, 'CD8A': .25, 'CD8B': .1,
                 'CD4': -.5, 'LEF1': -.5, 'CCR7': -.5, 'TCF7': -.3,
                 'TRDC': -.5, 'TRGC1': -.5, 'TRGC2': -.5})
    bias('MAIT', -1.5)
    add('gamma_delta_T', dict(TRDC=2.0, TRGC1=1.9, TRGC2=1.9, TRDV2=1.0,
                             TRGV9=.9, TRDV1=.7, KLRD1=.35, NKG7=.45,
                             CCL5=.35, GNLY=.2, GZMB=.2, PRF1=.3,
                             KLRB1=.15, CD4=-.8, CD8B=-.7, TRAC=-.35,
                             LEF1=-.3, CCR7=-.4))
    bias('gamma_delta_T', -.5)

    # Subtypes inherit the expression program of their parent population.
    add(bs, {'HLA-DRA': .1})
    add('B_naive', dict(IGHD=-.2))
    add('B_memory', dict(IGHD=.3, TCL1A=.3, CD27=.2, AIM2=.25, TNFRSF13B=.2))
    bias('B_naive', -.8)
    bias('B_memory', 1.0)
    add('CD16_monocyte', dict(FCGR3A=.25, MS4A7=.2, CDKN1C=.2,
                             S100A9=.2, VCAN=.1))
    bias('CD16_monocyte', 1.0)
    add('cDC2', dict(LYZ=.2, CTSS=.15, TYROBP=.3, FCER1G=.2,
                    LST1=.3, CD1C=.5, FCER1A=.5))
    bias('cDC2', .5)
    add('NK_CD56dim', dict(KLRC1=.1))
    add('NK_CD56bright', dict(XCL1=-.2, KLRC1=-.15, FCGR3A=-.15))
    bias('NK_CD56bright', -1.2)
    add('CD4_naive_T', dict(S100A4=.35, IL7R=.35, LTB=.25, IL32=.15))
    bias('CD4_naive_T', .5)
    add('Treg', dict(FOXP3=1., IL2RA=.55, CTLA4=.3, IKZF2=.25,
                    LTB=.3, S100A4=.45, ANXA1=.2, IL32=.3,
                    CCR7=.25, TCF7=.1, CD27=.2, IL7R=.35))
    bias('Treg', 0.)
    add('MAIT', dict(IL7R=.45, S100A4=.45, ANXA1=.45, IL32=.3,
                    SLC4A10=1., KLRB1=.3, ZBTB16=.55, IL18R1=.15,
                    IL18RAP=.2))
    add('MAIT', {'TRAV1-2': .4})
    bias('MAIT', -.5)
    add('gamma_delta_T', dict(TRDC=-1.2, TRGC1=-.4, TRGC2=-.4,
                             CD8B=-.3, TRAC=-.3, TRBC1=-.4, TRBC2=-.4))
    bias('gamma_delta_T', -1.)

    # Specific receptor/lineage evidence distinguishes rare T subsets from
    # ordinary memory T cells that share IL7R, KLRB1, or activation markers.
    add('MAIT', dict(IL7R=-.15, S100A4=-.15, ANXA1=-.2, IL32=-.1,
                    SLC4A10=.5, KLRB1=-.2, IL18RAP=.5))
    add('MAIT', {'TRAV1-2': .5})
    bias('MAIT', -2.5)
    add('CD4_naive_T', dict(S100A4=-.15, IL7R=-.15, LTB=-.1, IL32=-.05))
    bias('CD4_naive_T', .25)
    add('Treg', dict(FOXP3=.5, IL2RA=.4, RTKN2=.4, IKZF2=.2,
                    CTLA4=-.3, TIGIT=-.15, TNFRSF4=-.25))
    add('gamma_delta_T', dict(TRGC1=.3, TRGC2=.3))
    bias('gamma_delta_T', -.5)
    add('NK_CD56bright', dict(NCAM1=.25, XCL1=-.2, FCGR3A=-.15,
                             GZMK=.15, LEF1=.2, CCR7=.15))
    bias('NK_CD56bright', -1.8)
    add('cDC2', dict(CLEC10A=.25, CD1E=.3))
    bias('cDC2', 1.5)
    add('CD16_monocyte', dict(FCGR3A=.2, MS4A7=.2, TCF7L2=.2))
    bias('CD16_monocyte', 1.5)

    # Additional subtype markers and counter-evidence for overlapping states.
    add(cd4s, dict(TRDC=-.4, TRGC1=-.5, TRGC2=-.5))
    add('gamma_delta_T', dict(TRGC1=.4, TRGC2=-.4, TRDC=.2,
                             TRDV2=.5, TRGV9=.5, SOX13=.6, CD8A=-.3))
    add('MAIT', dict(NCR3=.5, CXCR6=.3, CD4=-.4))
    bias('MAIT', -2.)
    add('Treg', dict(IL32=-.15, S100A4=-.2, ANXA1=-.1, CD27=-.1,
                    FOXP3=.5, IL2RA=.3, RTKN2=.5, CCR8=.8,
                    LRRC32=.6, CD40LG=-.5, IL7R=-.15))
    add('cDC2', dict(CLEC10A=.2, CD1C=.25))
    bias('cDC2', 2.)
    bias('CD16_monocyte', 1.8)
    add('NK_CD56bright', dict(XCL2=-.15))
    bias('NK_CD56bright', -2.5)

    # Supporting markers for regulatory and innate-like T populations.
    add('Treg', dict(DUSP4=.5, IKZF4=.5, ENTPD1=.3, CTLA4=-.6))
    add('MAIT', dict(IL18R1=.3, IL18RAP=.45, CD4=-.3))
    add('CD8_TEM', dict(LINC02446=.25, TRGC2=.3))
    add('CD4_TEM', dict(CD8A=-.25, CD8B=-.3))
    add('CD4_naive_T', dict(TSHZ2=.25, TSPAN32=.15))

    # Blood Tregs are typically CD25-positive and CD127/IL7R-low.
    add('Treg', dict(IL7R=-.4, IL2RA=.25, RTKN2=.25))
    bias('Treg', 1.)
    add('B_memory', dict(FCRL2=.6, CD80=.3))

    add('MAIT', dict(CD8A=.5, CD8B=-.2, KLRB1=.15, TRGC1=-.3, TRDC=-.2))
    add('Treg', dict(FCRL3=.5, TNFRSF9=.5, IL1R2=.5))
    add('NK_CD56bright', dict(KIT=.25, NCAM1=.2))
    bias('NK_CD56bright', -3.)
    bias('CD16_monocyte', 2.1)

    # CD4, naive-state, and innate-lineage transcripts provide counter-evidence.
    add('MAIT', dict(CD4=-.8, CCR7=-.4, LEF1=-.2, TCF7=-.1,
                    FCER1G=-.3, TYROBP=-.2, TRGC1=-.2, TRDC=-.2))
    bias('MAIT', -1.5)
    add('CD8_TEM', dict(TRBC1=.2, TRBC2=.2))

    # Cap selected marker values using x - relu(x-cap). Other genes stay linear.
    caps = {
        'CD3D': 3., 'CD3E': 3., 'CD3G': 3., 'TRAC': 3.,
        'CD8A': 3., 'CD8B': 3., 'CD4': 2.5,
        'MS4A1': 3., 'CD79A': 3., 'CD79B': 3., 'CD74': 3.,
        'LYZ': 3.5, 'LST1': 3., 'TYROBP': 3., 'FCER1G': 3.,
        'S100A8': 3., 'S100A9': 3., 'S100A12': 3., 'FCGR3A': 3.,
        'GNLY': 3.5, 'NKG7': 3.5, 'GZMB': 3., 'GZMK': 3., 'CCL5': 3.,
        'TCL1A': 3., 'IGHD': 3., 'IGHM': 2.5, 'IGHG1': 2.5,
        'IGHG2': 2.5, 'IGHG3': 2.5, 'IGHA1': 2.5, 'IGHA2': 2.5,
        'JCHAIN': 3., 'TRDC': 3., 'TRGC1': 3., 'TRGC2': 3.,
        'SLC4A10': 3., 'TRAV1-2': 3., 'FOXP3': 3., 'IL2RA': 3.,
        'CTLA4': 3., 'TCF7': 3., 'LEF1': 3., 'CCR7': 3., 'IL7R': 3.,
        'KLRB1': 3., 'XCL1': 3., 'XCL2': 3.,
    }
    available = [(g, cap) for g, cap in caps.items() if g in idx]
    guards = [
        ('MAIT', {'SLC4A10': 1., 'TRAV1-2': 1., 'ZBTB16': .7,
                  'IL18RAP': .5}, 1., -2.),
        ('Treg', {'FOXP3': 1., 'IL2RA': 1., 'RTKN2': .5}, 1., -2.),
        ('gamma_delta_T', {'CD3D': 1., 'CD3E': .7, 'CD3G': .7,
                           'TRGC1': .5, 'TRGC2': .5}, 2.5, -1.5),
    ]
    hinges = [
        ('Treg', {'CTLA4': 1.}, -1., 1.),
        ('gamma_delta_T', {'TYROBP': 1., 'FCER1G': 1., 'CD3D': -1.,
                           'CD3E': -1., 'CD3G': -1.,
                           'TRGC1': -.5, 'TRGC2': -.5}, -1., -1.),
    ]
    hidden_size = len(available) + len(guards) + len(hinges)
    W1 = np.zeros((hidden_size, len(features)), dtype=np.float32)
    b1 = np.zeros(hidden_size, dtype=np.float32)
    W2 = np.zeros((len(classes), hidden_size), dtype=np.float32)
    for j, (g, cap) in enumerate(available):
        W1[j, idx[g]] = 1.
        b1[j] = -cap
        W2[:, j] = -W[:, idx[g]]
    for j, (name, evidence, threshold, penalty) in enumerate(guards, len(available)):
        for g, weight in evidence.items():
            if g in idx:
                W1[j, idx[g]] = -weight
        b1[j] = threshold
        W2[ci[name], j] = penalty
    for j, (name, evidence, intercept, gain) in enumerate(hinges, len(available) + len(guards)):
        for g, weight in evidence.items():
            if g in idx:
                W1[j, idx[g]] = weight
        b1[j] = intercept
        W2[ci[name], j] = gain
    return dict(W0=W, b=b, W1=W1, b1=b1, W2=W2)

