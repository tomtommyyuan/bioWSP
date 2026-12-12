"""Hand-specified PBMC marker classifier; no data-dependent parameters."""

import numpy as np


def build(features, classes):
    genes = {gene: i for i, gene in enumerate(features)}
    labels = {label: i for i, label in enumerate(classes)}
    w = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(names, markers, scale=1.0):
        if isinstance(names, str):
            names = [names]
        for name in names:
            for gene, weight in markers.items():
                if gene in genes:
                    w[labels[name], genes[gene]] += scale * weight

    def bias(name, value):
        b[labels[name]] = value

    bs = ['B_naive', 'B_memory']
    monos = ['CD14_monocyte', 'CD16_monocyte']
    nks = ['NK_CD56dim', 'NK_CD56bright']
    cd4 = ['CD4_naive_T', 'CD4_TCM', 'CD4_TEM', 'Treg']
    cd8 = ['CD8_naive_T', 'CD8_TEM']
    ts = cd4 + cd8 + ['MAIT', 'gamma_delta_T']

    # Shared lineage evidence makes subtype comparisons depend on their markers.
    add(bs, dict(MS4A1=0.9, CD79A=0.9, CD79B=0.5, CD19=0.3,
                 CD22=0.3, CD37=0.2, CD74=0.15,
                 CD3D=-0.5, CD3E=-0.5, NKG7=-0.4, LYZ=-0.4,
                 TYROBP=-0.3))
    add('B_naive', dict(TCL1A=1.6, IGHD=0.9, IGHM=0.25, FCER2=0.5,
                        IL4R=0.3, YBX3=0.2, TNFRSF13B=-0.25, AIM2=-0.2))
    add('B_memory', dict(CD27=0.6, TNFRSF13B=0.9, AIM2=0.7, COCH=0.7,
                         CD82=0.35, IGHG1=0.25, IGHG2=0.25, IGHG3=0.25,
                         IGHA1=0.25, IGHA2=0.25, TCL1A=-0.65, IGHD=-0.15))
    bias('B_naive', -0.8)
    bias('B_memory', 2.2)

    add(monos, dict(LYZ=0.65, LST1=0.65, TYROBP=0.45, CTSS=0.35,
                    AIF1=0.35, CST3=0.25, FCER1G=0.25, CTSD=0.2,
                    CD3D=-0.45, CD3E=-0.45, MS4A1=-0.4, CD79A=-0.4,
                    GNLY=-0.5, NKG7=-0.25))
    add('CD14_monocyte', dict(S100A8=0.6, S100A9=0.5, S100A12=0.6,
                              VCAN=0.7, CD14=0.4, FCN1=0.55,
                              FCGR3A=-0.4, CDKN1C=-0.4))
    add('CD16_monocyte', dict(FCGR3A=1.0, MS4A7=0.6, CDKN1C=0.8,
                              SIGLEC10=0.3, LILRA1=0.4, IFITM3=0.3,
                              S100A8=-0.3, S100A12=-0.3))
    bias('CD16_monocyte', 1.5)

    add('cDC2', {'HLA-DRA': 0.5, 'CD74': 0.3, 'CST3': 0.4,
                 'CTSS': 0.3, 'LYZ': 0.2, 'CD1C': 2.0, 'CLEC10A': 1.4,
                 'FCER1A': 1.6, 'CD1E': 0.5, 'S100A8': -0.4,
                 'S100A9': -0.25, 'FCGR3A': -0.4, 'CD3D': -0.5,
                 'CD3E': -0.5, 'MS4A1': -0.7, 'CD79A': -0.8,
                 'NKG7': -0.4})
    add('cDC2', {'HLA-DQA1': 0.25})
    bias('cDC2', 4.7)
    add('pDC', {'LILRA4': 1.5, 'CLEC4C': 1.5, 'TCF4': 0.9,
                'IL3RA': 0.9, 'JCHAIN': 0.7, 'GZMB': 0.5, 'IRF7': 0.2,
                'PLD4': 0.4, 'PACSIN1': 0.5, 'HLA-DRA': 0.3,
                'CD74': 0.2, 'NKG7': -0.5, 'LYZ': -0.3,
                'CD3D': -0.5, 'CD3E': -0.5, 'CD79A': -0.5})

    add(nks, dict(NKG7=0.7, GNLY=0.6, PRF1=0.4, KLRD1=0.5,
                  CTSW=0.2, FCER1G=0.45, TYROBP=0.4, KLRF1=0.35,
                  CD3D=-0.75, CD3E=-0.85, TRAC=-0.65,
                  TRBC1=-0.2, TRBC2=-0.25, CD8B=-0.65,
                  LYZ=-0.35, CD79A=-0.5, MS4A1=-0.4))
    add('NK_CD56dim', dict(FCGR3A=0.65, FGFBP2=0.7, GZMB=0.25,
                           GZMH=0.25, SPON2=0.3, XCL1=-0.1, XCL2=-0.1))
    add('NK_CD56bright', dict(XCL1=0.8, XCL2=0.8, GZMK=0.5,
                              NCAM1=0.9, KLRC1=0.3, IL7R=0.3,
                              CD2=0.2, FGFBP2=-0.65, FCGR3A=-0.45,
                              GZMB=-0.2))
    bias('NK_CD56bright', -2.8)

    add(ts, dict(CD3D=0.65, CD3E=0.65, TRAC=0.55, CD3G=0.25,
                 TRBC1=0.25, TRBC2=0.3, LCK=0.25, BCL11B=0.3,
                 CD2=0.15, TRAT1=0.15, LYZ=-0.3, TYROBP=-0.35,
                 FCER1G=-0.35, CD79A=-0.4, MS4A1=-0.35))
    add(cd4, dict(CD4=0.6, IL7R=0.2, LTB=0.15, CD8B=-0.85,
                  CD8A=-0.4, TRDC=-0.6, TRGC1=-0.35, TRGC2=-0.35))
    add(cd8, dict(CD8B=1.0, CD8A=0.55, CD4=-0.25,
                  TRDC=-0.45, TRGC1=-0.35, TRGC2=-0.35))
    add(cd4 + cd8, {'SLC4A10': -0.7, 'ZBTB16': -0.2, 'TRAV1-2': -0.4})

    naive = dict(CCR7=0.65, LEF1=0.75, TCF7=0.4, SELL=0.2,
                 MAL=0.5, NOSIP=0.15, LTB=0.2, IL7R=0.1,
                 S100A4=-0.4, GZMK=-0.6, CCL5=-0.5,
                 GZMH=-0.3, NKG7=-0.15)
    add(['CD4_naive_T', 'CD8_naive_T'], naive)
    add(['CD4_naive_T', 'CD8_naive_T'], dict(S100A4=0.1))
    bias('CD4_naive_T', 0.95)
    bias('CD8_naive_T', 0.05)
    add('CD4_TCM', dict(CCR7=0.5, LEF1=0.1, TCF7=0.2,
                        IL7R=0.55, AQP3=0.4, S100A4=0.4, LTB=0.2,
                        GPR183=0.2, ANXA1=0.15, CCL5=-0.3,
                        GZMK=-0.15, NKG7=-0.15))
    bias('CD4_TCM', -0.4)
    add('CD4_TEM', dict(IL7R=0.4, GZMK=0.55, CCL5=0.35,
                        S100A4=0.3, ANXA1=0.35, GZMA=0.15,
                        KLRB1=0.25, CXCR6=0.3, CCR6=0.25, RORA=0.2,
                        LEF1=-0.5, CCR7=-0.45, SELL=-0.1))
    add('CD4_TEM', dict(GZMA=0.25, CST7=0.2, CCL4=0.15, LGALS1=0.15))
    bias('CD4_TEM', -1.15)
    add('Treg', dict(IL2RA=2.2, FOXP3=3.5, CTLA4=1.4, IKZF2=0.7,
                     TIGIT=0.8, RTKN2=1.2, TNFRSF4=0.3, TNFRSF18=0.2,
                     IL7R=-0.45, CCL5=-0.3, GZMK=-0.3,
                     CCR7=0.2, TCF7=0.15, LEF1=0.2, MAL=0.15))
    add('Treg', dict(TRDC=-0.5, CD8A=-0.3, CD8B=-0.5))
    bias('Treg', 2.4)
    add('CD8_TEM', dict(CCL5=0.5, NKG7=0.35, GZMK=0.45,
                        GZMH=0.35, PRF1=0.2, CTSW=0.2,
                        GZMA=0.2, CST7=0.25, CCR7=-0.45,
                        LEF1=-0.5, MAL=-0.2))
    bias('CD8_TEM', 0.0)
    add('MAIT', {'CD8A': 0.3, 'IL7R': 0.15, 'SLC4A10': 3.3,
                 'KLRB1': 1.4, 'ZBTB16': 1.1, 'TRAV1-2': 0.9,
                 'NCR3': 0.4, 'RORA': 0.3, 'CCR6': 0.4,
                 'IL18R1': 0.7, 'DPP4': 0.2,
                 'FCER1G': -0.3, 'TYROBP': -0.3, 'GPR183': -0.3,
                 'AQP3': -0.2,
                 'CXCR6': 0.4, 'GZMK': 0.25, 'CCR7': -0.5,
                 'LEF1': -0.5, 'CD4': -1.2, 'TRDC': -0.8,
                 'TRGC1': -0.8, 'TRGC2': -0.8})
    add('MAIT', dict(GZMK=0.25, NKG7=0.25, GZMA=0.2, PRF1=0.15,
                     CTSW=0.2, KLRG1=0.3, CCR7=-0.3, LEF1=-0.1,
                     GPR183=-0.4, AQP3=-0.1))
    bias('MAIT', 0.5)
    add('gamma_delta_T', dict(TRDC=1.5, TRGC1=2.1, TRGC2=1.0,
                              TRDV2=0.5, TRGV9=0.5, KLRD1=0.3,
                              NKG7=0.15, GZMH=0.15, CD4=-0.5,
                              CD8B=-1.0, SLC4A10=-0.5, CCR7=-0.4,
                              LEF1=-0.4, TRAC=-0.65))
    bias('gamma_delta_T', -0.8)

    h_rows, h_bias, h_out = [], [], []

    # Clip abundant marker contributions: x - relu(x - cap).
    # Thus transcript abundance cannot overwhelm independent lineage evidence.
    capped = '''MS4A1 CD79A CD79B TCL1A IGHD IGHM TNFRSF13B AIM2
    S100A8 S100A9 S100A12 LYZ LST1 TYROBP FCER1G CST3 FCGR3A
    MS4A7 CD1C FCER1A GZMB JCHAIN NKG7 GNLY PRF1 KLRD1
    FGFBP2 XCL1 XCL2 GZMK CD3D CD3E TRAC CD8A CD8B CD4
    CCR7 LEF1 TCF7 MAL LTB IL7R S100A4 CCL5 IL2RA FOXP3 CTLA4
    KLRB1 SLC4A10 TRDC TRGC1 TRGC2'''.split()
    for gene in capped:
        if gene not in genes:
            continue
        i = genes[gene]
        row = np.zeros(len(features), dtype=np.float32)
        row[i] = 1.0
        h_rows.append(row)
        cap = {'KLRB1': 5.0, 'SLC4A10': 4.0, 'TRDC': 4.0,
               'GZMK': 4.0}.get(gene, 3.0)
        h_bias.append(-cap)
        h_out.append(-w[:, i].copy())

    def require(names, markers, threshold, penalty):
        if isinstance(names, str):
            names = [names]
        row = np.zeros(len(features), dtype=np.float32)
        out = np.zeros(len(classes), dtype=np.float32)
        for gene, coefficient in markers.items():
            if gene in genes:
                row[genes[gene]] = -coefficient
        for name in names:
            out[labels[name]] = -penalty
        h_rows.append(row)
        h_bias.append(threshold)
        h_out.append(out)

    # Soft evidence requirements permit dropout in any individual gene.
    require(bs, dict(CD79A=1.0, MS4A1=0.8, CD79B=0.6), 2.0, 2.0)
    require(monos, dict(LYZ=1.0, LST1=0.7, CST3=0.7), 2.0, 2.0)
    require(nks, dict(NKG7=1.0, GNLY=0.5, KLRD1=0.5), 2.0, 2.0)
    require(ts, dict(CD3D=1.0, CD3E=1.0, TRAC=0.5,
                     TRBC1=0.5, TRBC2=0.5), 2.0, 2.0)
    require('Treg', dict(FOXP3=1.0, IL2RA=0.8, CTLA4=0.6,
                         RTKN2=0.3), 2.0, 2.0)
    require('NK_CD56bright', dict(XCL1=1.0, XCL2=1.0, GZMK=1.0,
                                  NCAM1=1.0), 1.5, 1.0)
    require('cDC2', dict(CD1C=1.0, CLEC10A=1.0, FCER1A=1.0), 1.0, 1.0)
    require('pDC', dict(TCF4=1.0, LILRA4=1.0, CLEC4C=1.0,
                        JCHAIN=1.0, IL3RA=1.0), 2.0, 1.0)
    require('MAIT', {'SLC4A10': 1.0, 'TRAV1-2': 1.0, 'ZBTB16': 0.6,
                     'KLRB1': 0.5, 'IL18R1': 0.3}, 3.0, 1.5)
    require('gamma_delta_T', dict(TRGC1=1.2, TRGC2=0.4, TRDC=1.0),
            3.0, 1.0)
    require(['gamma_delta_T', 'MAIT'], dict(CD3D=1.0, CD3E=1.0, CD3G=1.0),
            3.0, 2.0)

    return dict(W0=w, b=b, W1=np.stack(h_rows),
                b1=np.asarray(h_bias, dtype=np.float32),
                W2=np.stack(h_out, axis=1))
