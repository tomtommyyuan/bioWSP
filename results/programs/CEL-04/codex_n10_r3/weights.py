import numpy as np


def build(features, classes):
    """Hand-written lineage and differentiation scores; no fitted parameters."""
    idx = {g: i for i, g in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(c, genes):
        for g, v in genes.items():
            if g in idx:
                W0[ci[c], idx[g]] += v

    add('B_cell', dict(MS4A1=1.5, CD79A=1.4, CD79B=1.0, CD19=1.2,
                      CD74=.4, **{'HLA-DRA': .3}, CD37=.3, CD22=.6,
                      CD3D=-.5, NKG7=-.3, LYZ=-.3))
    b[ci['B_cell']] = -1
    add('CD14_monocyte', dict(LYZ=.6, S100A8=.8, S100A9=.8, S100A12=.4,
                            CD14=.7, FCN1=.6, LST1=.5, TYROBP=.3,
                            FCER1G=.3, CTSS=.2, CST3=.3, AIF1=.4,
                            LGALS3=.3, VCAN=.4, MNDA=.3, CD3D=-.6))
    b[ci['CD14_monocyte']] = -2
    add('CD34_progenitor', dict(CD34=4., SPINK2=4., KIT=1.4, GATA2=2.,
                              SOX4=2., MEIS1=1.2, HLF=1.2, AVP=1., PROM1=1.,
                              MPO=1.3, ELANE=1.3, AZU1=1.1, PRTN3=1.1,
                              CTSG=1., CRHBP=1., CYTL1=.8, EGFL7=.6,
                              PRSS57=1., SMIM24=.8, MMRN1=.6, FLT3=.8,
                              GATA1=.7, DNTT=1., IGLL1=.8, VPREB1=.8,
                              MYB=1., MYC=.5, H2AFZ=.3, STMN1=.6,
                              TUBA1B=.5, TUBB=.4, HMGB2=.4,
                              NUSAP1=.5, CENPF=.5, TOP2A=.5, CDK6=.8,
                              PF4=1.5, PPBP=1.5, ITGA2B=1.2, GP9=1.,
                              HBB=1., HBA1=1., HBA2=1., ALAS2=1.2,
                              AHSP=1.5, GYPA=1.2, KLF1=1.,
                              CLC=1.5, PRG2=1.5, RNASE2=1., RNASE3=1.,
                              CD3D=-1.5, CD3E=-.7, CD3G=-.7,
                              IL32=-.5, LTB=-.3, MS4A1=-1., CD79A=-.5,
                              NKG7=-.5, LYZ=-.2))
    b[ci['CD34_progenitor']] = 2.
    add('NK_cell', dict(NKG7=1.2, GNLY=1.4, KLRD1=.7, PRF1=.7, GZMB=.4,
                       GZMH=.5, CTSW=.5, KLRF1=.6, FCGR3A=.5, FGFBP2=.5,
                       XCL1=.4, XCL2=.4, CD3D=-.8, CD3E=-.6, CD3G=-.5,
                       CD8B=-.6, LYZ=-.3))
    b[ci['NK_cell']] = -1.5
    tclasses = ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg')
    for c in tclasses:
        add(c, dict(CD3D=.8, CD3E=.6, CD3G=.6, CD2=.35, LCK=.25,
                    TRAT1=.3, CD247=.2, CD7=.15, LTB=.2,
                    MS4A1=-.6, CD79A=-.6, LYZ=-.4, S100A9=-.4,
                    GNLY=-.5, FCER1G=-.3, SPINK2=-.5))
    naive = dict(CCR7=.6, SELL=.25, TCF7=.5, LEF1=.7, MAL=.45,
                 NOSIP=.2, NELL2=.2, PASK=.25, BACH2=.2,
                 S100A4=-.35, S100A6=-.1, GZMK=-.4, CCL5=-.35,
                 IL32=-.15, ANXA1=-.25)
    for c in ('CD4_naive_T', 'CD8_naive_T'):
        add(c, naive)
        add(c, dict(FOXP3=-.7, IL2RA=-.5, CTLA4=-.5))
    add('CD4_naive_T', dict(CD4=.6, CD8A=-.8, CD8B=-1., IL7R=.2,
                          MAL=.2, NELL2=-.1))
    b[ci['CD4_naive_T']] = 2.5
    add('CD8_naive_T', dict(CD8A=2.5, CD8B=3.2, CD4=-.5,
                          CTSW=.35, NKG7=.25, GZMA=.5, CCL5=.5,
                          NELL2=.6, LEF1=.2, LTB=-.15))
    b[ci['CD8_naive_T']] = 2.
    add('CD4_memory_T', dict(CD4=.6, IL7R=.8, S100A4=1.2, S100A6=.4,
                            ANXA1=.4, IL32=.15, AQP3=.9, GZMK=.7, CD40LG=.6,
                            KLRB1=.6, CCL5=.25, CCR6=.4, RORA=.3,
                            LEF1=-.35, TCF7=-.2, CD8A=-.7, CD8B=-1.,
                            FOXP3=-.8, IL2RA=-.6, CTLA4=-.5, IKZF2=-.3))
    b[ci['CD4_memory_T']] = -.5
    add('Treg', dict(CD4=.6, FOXP3=4., IL2RA=3., CTLA4=2.,
                     IKZF2=1.4, TIGIT=1.2, TNFRSF18=.7, TNFRSF4=.6,
                     LRRC32=.8, RTKN2=1.8, FCRL3=.6, LAIR2=.6,
                     CCR4=.4, IL32=1.3, S100A4=.2, S100A6=.1,
                     TNFRSF1B=.6, ICOS=.8, DUSP4=.5, CCR8=.8,
                     IL1R2=.5, LGALS1=.3, LAYN=.6, ENTPD1=.6,
                     IL7R=-.8, CCR7=.1, CD8A=-.8, CD8B=-1.))
    b[ci['Treg']] = 0.

    # Cap strong marker counts, retaining expression differences above the
    # detection floor: min(x, 5) = x - relu(x - 5).
    capped = '''MS4A1 CD79A CD79B CD19 CD74 HLA-DRA LYZ S100A8 S100A9
    CD14 FCN1 LST1 TYROBP FCER1G CST3 CD34 SPINK2 KIT GATA2 SOX4
    NKG7 GNLY KLRD1 PRF1 GZMB GZMH CTSW FCGR3A CD3D CD3E CD3G
    CD2 CD7 LTB CD4 CD8A CD8B CCR7 SELL TCF7 LEF1 MAL NOSIP NELL2
    PASK BACH2 S100A4 S100A6 GZMK CCL5 IL32 ANXA1 IL7R AQP3 KLRB1
    FOXP3 IL2RA CTLA4 IKZF2 TIGIT TNFRSF18 TNFRSF4 RTKN2 CCR4'''.split()
    capped = [g for g in capped if g in idx]
    W1 = np.zeros((len(capped), len(features)), dtype=np.float32)
    W2 = np.zeros((len(classes), len(capped)), dtype=np.float32)
    for k, g in enumerate(capped):
        W1[k, idx[g]] = 1.
        W2[:, k] = -W0[:, idx[g]]
    return dict(W0=W0, b=b, W1=W1,
                b1=np.full(len(capped), -5., dtype=np.float32), W2=W2)
