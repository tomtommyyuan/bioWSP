"""Hand-written PBMC marker classifier; no learned parameters or data access."""

import numpy as np


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(names, markers):
        if isinstance(names, str):
            names = [names]
        for name in names:
            for gene, weight in markers.items():
                if gene in idx:
                    W0[ci[name], idx[gene]] += weight

    B = ['B_naive', 'B_memory']
    M = ['CD14_monocyte', 'CD16_monocyte']
    NK = ['NK_CD56dim', 'NK_CD56bright']
    T = ['CD4_naive_T', 'CD4_TCM', 'CD4_TEM', 'Treg',
         'CD8_naive_T', 'CD8_TEM', 'MAIT', 'gamma_delta_T']
    add(B, dict(MS4A1=1.0, CD79A=1.0, CD79B=.6, CD19=.7,
                BANK1=.5, CD37=.2, CD74=.3, **{'HLA-DRA': .25},
                LYZ=-.5, NKG7=-.3, CD3D=-.7, TRAC=-.5))
    add('B_naive', dict(TCL1A=1.5, IGHD=.8, IGHM=.25, FCER2=.6,
                        IL4R=.3, CD27=-.3, TNFRSF13B=-.5, AIM2=-.5))
    add('B_memory', dict(CD27=.7, TNFRSF13B=.8, AIM2=.8, FCRL5=.6,
                         FCRL2=.5, CD80=.3, IGHG1=.35, IGHA1=.35,
                         IGHG2=.3, TCL1A=-.8, IGHD=-.3))
    b[ci['B_memory']] = 1.0

    add(M, dict(LYZ=1.0, LST1=.8, TYROBP=.5, FCER1G=.5, AIF1=.5,
                CTSS=.4, CST3=.3, CD3D=-.5, TRAC=-.5, MS4A1=-.7,
                CD79A=-.5, GNLY=-.6))
    add('CD14_monocyte', dict(CD14=.8, S100A8=.65, S100A9=.65,
                              S100A12=.4, FCN1=.7, VCAN=.7,
                              FCGR3A=-.4, MS4A7=-.2))
    add('CD16_monocyte', dict(FCGR3A=1.0, MS4A7=1.0, LILRA1=.8,
                              SIGLEC10=.6, CSF1R=.4, IFITM3=.35,
                              S100A8=-.4, S100A9=-.3, VCAN=-.5))
    add('cDC2', dict(CD1C=1.8, FCER1A=1.5, CLEC10A=1.2, CD1E=.8,
                     CLEC4A=.4, **{'HLA-DRA': .5}, CD74=.4, CST3=.5,
                     LYZ=.25, LST1=-.3, S100A8=-.5, S100A9=-.5,
                     NKG7=-.5, MS4A1=-.8, CD79A=-.7, CD3D=-.5, TRAC=-.5))
    add('pDC', dict(LILRA4=2.0, CLEC4C=1.6, TCF4=1.2, IL3RA=.8,
                    JCHAIN=1.0, GZMB=.7, PLD4=.6, IRF7=.4,
                    SERPINF1=.7, SCT=1.0, **{'HLA-DRA': .4}, CD74=.25,
                    LYZ=-.6, MS4A1=-.8, CD3D=-.8, NKG7=-.8))
    b[ci['pDC']] = -1.0

    add(NK, dict(NKG7=1.0, GNLY=.7, KLRD1=.7, CD247=.5,
                 TYROBP=.7, FCER1G=.7, CD3D=-1.5, CD3E=-1.2,
                 TRAC=-1.0, CD8B=-.8, TRDC=-.5,
                 LYZ=-.5, MS4A1=-.6, CD79A=-.6))
    add('NK_CD56dim', dict(FCGR3A=.8, FGFBP2=.8, SPON2=.5, GZMB=.4,
                           PRF1=.3, GZMH=.3, XCL1=-.3, XCL2=-.3, GZMK=-.4))
    add('NK_CD56bright', dict(XCL1=1.2, XCL2=1.2, NCAM1=1.0,
                              IL7R=.35, KLRC1=.6, GZMK=.8, CD7=.3,
                              FCGR3A=-.8, FGFBP2=-.8, SPON2=-.3, GZMB=-.1))
    b[ci['NK_CD56bright']] = -1.0

    add(T, dict(CD3D=1.1, CD3E=1.0, CD3G=.6, TRAC=1.0,
                TRBC1=.5, TRBC2=.5, CD247=.3,
                LYZ=-.8, LST1=-.8, MS4A1=-.8, CD79A=-.5))
    add(['CD4_naive_T', 'CD4_TCM', 'CD4_TEM', 'Treg'],
        dict(CD4=.65, CD8A=-.6, CD8B=-.9))
    add(['CD8_naive_T', 'CD8_TEM'], dict(CD8A=.9, CD8B=1.3, CD4=-.4))
    add(['CD4_naive_T', 'CD8_naive_T'],
        dict(CCR7=.9, LEF1=1.0, TCF7=.65, SELL=.4, MAL=.6,
             NOSIP=.35, LDHB=.2, S100A4=-.6, GZMK=-.7, CCL5=-.6, GZMA=-.3))
    add('CD4_naive_T', dict(IL7R=.35))
    add('CD8_naive_T', dict(IL7R=-.15))
    add('CD4_TCM', dict(IL7R=.8, AQP3=.35, CCR7=.4, LEF1=.15,
                        TCF7=.2, SELL=.15, S100A4=.6, LTB=.25,
                        GPR183=.35, ANXA1=.15, CCL5=-.5, GZMK=-.35))
    add('CD4_TEM', dict(IL7R=.55, S100A4=.6, ANXA1=.6, GZMK=.65,
                        GZMA=.4, CCL5=.25, KLRB1=.3, CCR6=.3,
                        CCR7=-.3, LEF1=-.4, TCF7=-.2))
    add('Treg', dict(IL2RA=1.2, FOXP3=2.0, CTLA4=1.2, IKZF2=.65,
                     RTKN2=.8, TIGIT=.5, TNFRSF18=.65, TNFRSF4=.65,
                     IL7R=-.5, GZMK=-.5))
    b[ci['Treg']] = -2.0
    add('CD8_TEM', dict(CCL5=.65, GZMK=.65, GZMA=.4, NKG7=.4,
                        CST7=.5, GZMH=.35, CCR7=-.3, LEF1=-.4,
                        TCF7=-.2, IL7R=-.15))
    add('MAIT', dict(CD8A=.4, CD8B=.1, KLRB1=.7, SLC4A10=1.8,
                     **{'TRAV1-2': 1.5}, ZBTB16=.6, IL18RAP=.8,
                     IL18R1=.6, CCR6=.5, DPP4=.4, RORA=.3, GZMK=.4))
    b[ci['MAIT']] = -3.0
    add('gamma_delta_T', dict(TRDC=2.0, TRGC1=1.5, TRGC2=1.5,
                              TRDV2=1.5, TRGV9=.75, KLRC1=.3,
                              NKG7=.25, CD8B=-.8))
    b[ci['gamma_delta_T']] = -2.0
    # Manual calibration of overlapping immune programs. Dendritic cells share
    # much of the myeloid program; uncommon T subsets share memory T programs.
    add('cDC2', dict(LYZ=1.0, LST1=.5, TYROBP=.3, FCER1G=.3,
                     AIF1=.4, CTSS=.5, CD1C=.6, FCER1A=.5, CLEC10A=.6))
    b[ci['cDC2']] += 1.0
    add('CD16_monocyte', dict(FCGR3A=.8, MS4A7=.3, LILRB1=.3))
    b[ci['CD16_monocyte']] += 1.0
    add(NK, dict(TYROBP=.3, FCER1G=.3, KLRD1=.2))
    b[ci['NK_CD56dim']] += 1.0
    b[ci['NK_CD56bright']] -= 2.0
    add('CD4_naive_T', dict(S100A4=.45, CCR7=.3, LEF1=.2, NOSIP=.15))
    b[ci['CD4_naive_T']] += 1.0
    b[ci['CD4_TCM']] += 1.2
    add('Treg', dict(FOXP3=1.0, IKZF2=.35, RTKN2=.8, CTLA4=.8,
                     IL2RA=.8, TNFRSF18=.3, TIGIT=.3, IL7R=.4))
    b[ci['Treg']] += 2.0
    add('MAIT', dict(KLRB1=.7, SLC4A10=1.0, IL18RAP=.4, IL18R1=.6,
                     **{'TRAV1-2': .3}, ZBTB16=.2, RORA=.1,
                     S100A4=.5, ANXA1=.35, GZMA=.3, CCL5=.3, IL7R=.3))
    b[ci['MAIT']] += 2.0
    add('gamma_delta_T', dict(TRDC=.8, TRGC1=.5, TRGC2=.5))
    b[ci['gamma_delta_T']] += 1.0

    # Lineage-specific support distinguishes innate-like T cells from other
    # cells expressing the same cytotoxic or CD161-positive memory programs.
    hidden_weights, hidden_biases, hidden_outputs = [], [], []

    def hinge(markers, offset, outputs):
        row = np.zeros(len(features), dtype=np.float32)
        for gene, weight in markers.items():
            if gene in idx:
                row[idx[gene]] = weight
        out = np.zeros(len(classes), dtype=np.float32)
        for name, weight in outputs.items():
            out[ci[name]] = weight
        hidden_weights.append(row)
        hidden_biases.append(offset)
        hidden_outputs.append(out)

    hinge({'SLC4A10': -1.0, 'TRAV1-2': -.8, 'ZBTB16': -.5,
           'IL18RAP': -.5}, 1.5, {'MAIT': -1.8})
    add('MAIT', dict(KLRB1=-.4, SLC4A10=1.2, **{'TRAV1-2': .7}, IL18RAP=.4))
    hinge(dict(TRGC1=-1.0, TRGC2=-1.0, TRDV2=-.7, TRGV9=-.5),
          1.5, {'gamma_delta_T': -2.0})
    add('gamma_delta_T', dict(TRDC=-.8, TRGC1=.5, TRGC2=.5, TRDV2=.5, TRGV9=.5))
    b[ci['gamma_delta_T']] -= 1.0
    add('Treg', dict(FOXP3=1.0, CTLA4=.5, IL2RA=.5, RTKN2=.5,
                     LEF1=.3, CCR7=.3, TCF7=.3, SELL=.1))
    b[ci['Treg']] += 2.0
    add('CD8_naive_T', dict(S100A4=.45, CCR7=.3, LEF1=.2, NOSIP=.15))
    b[ci['CD8_naive_T']] += 1.0
    add('cDC2', dict(CD1C=.4, FCER1A=.4, CLEC10A=.3, CD1E=.3))
    b[ci['B_memory']] += 1.3
    add('NK_CD56bright', dict(NCAM1=.5, TCF7=.4, KLRC1=.3, GZMK=.25,
                              XCL1=-.3, XCL2=-.3))

    # Regulatory identity needs more than a general activation program.
    hinge(dict(FOXP3=-1.0, RTKN2=-.8, IL2RA=-.3),
          1.5, {'Treg': -3.0})
    add('Treg', dict(FOXP3=1.0, RTKN2=.5, CTLA4=-.5,
                     NKG7=-.4, CCL5=-.3, TRDC=-.4))
    add('MAIT', dict(KLRB1=.15))
    add('NK_CD56bright', dict(KLRC1=-.3, GZMK=-.25))
    add('gamma_delta_T', dict(CD8B=-.7))
    b[ci['CD8_naive_T']] -= .8
    b[ci['CD4_TEM']] += 1.3

    # Receptor identity helps separate cytotoxic alpha-beta, gamma-delta,
    # and NK programs even when their granzymes overlap.
    add('gamma_delta_T', dict(TRAC=-.8, TRBC1=-.3, TRBC2=-.3, CD8B=.7,
                              TRDV1=.75, TRDV3=.75, TRGV4=.5, TRGV5=.5,
                              TRGV8=.5, TRGV2=.5, TRGV3=.5))
    b[ci['gamma_delta_T']] += 2.0
    add(['CD4_naive_T', 'CD4_TCM', 'CD4_TEM', 'Treg'],
        dict(TYROBP=-.4, FCER1G=-.3, TRDC=-.25, TRGC1=-.3, TRGC2=-.3))
    add('Treg', dict(IKZF2=.7, CTLA4=-.4, RTKN2=.5, FOXP3=.5,
                     IL7R=-.4, CCR8=.7, LAYN=.5, LRRC32=.7, IKZF4=.6,
                     FCRL3=.6, DUSP4=.4, TRGC1=-.5, TRGC2=-.5))
    b[ci['Treg']] += .8
    add('MAIT', dict(CD4=-.6, FOXP3=-.4, CCR7=-.5, LEF1=-.5,
                     TRGC1=-.6, TRGC2=-.6, TRDC=-.4,
                     TYROBP=-.5, FCER1G=-.5, NCR3=.7, RORC=.4,
                     IL23R=.4, CCR6=.3, KLRB1=.2, IL18R1=.25))
    b[ci['MAIT']] += 1.0
    add('CD4_TEM', dict(CCL5=.2, GZMA=.15, RORA=.25, CXCR6=.4))
    b[ci['CD4_TEM']] -= .5
    add('CD4_TCM', dict(CCR7=.15, SELL=.15, TCF7=.1))
    add('NK_CD56bright', dict(GNLY=-.25, GZMB=-.25, FGFBP2=-.2,
                              GZMK=.2, TCF7=.2, NCAM1=.3))
    b[ci['NK_CD56bright']] += 1.0

    # min(a,b) = a - relu(a-b): reward paired markers, so an isolated
    # shared activation marker is less influential than coexpression.
    def pair(name, first, second, strength):
        if first in idx and second in idx:
            add(name, {first: strength})
            hinge({first: 1.0, second: -1.0}, 0.0, {name: -strength})

    pair('Treg', 'FOXP3', 'IL2RA', 1.0)
    pair('Treg', 'RTKN2', 'IL2RA', .75)
    pair('Treg', 'CTLA4', 'IKZF2', .6)
    hinge(dict(CTLA4=1.0), -2.0, {'Treg': -1.0})
    hinge(dict(IKZF2=1.0), -2.0, {'Treg': -.3})
    add('Treg', dict(ENTPD1=.7, ICOS=.4))
    b[ci['Treg']] -= .5
    pair('MAIT', 'KLRB1', 'IL18RAP', 1.2)
    pair('MAIT', 'KLRB1', 'SLC4A10', .8)
    pair('MAIT', 'KLRB1', 'TRAV1-2', 1.0)
    pair('MAIT', 'KLRB1', 'ZBTB16', .8)
    add('MAIT', dict(KLRB1=-.1, CD4=-.3, TRGC1=-.2, TRGC2=-.2))
    b[ci['MAIT']] -= .8
    pair('gamma_delta_T', 'TRDC', 'TRGC1', .8)
    pair('gamma_delta_T', 'TRDC', 'TRGC2', .8)
    pair('gamma_delta_T', 'TRDV2', 'TRGV9', .8)
    add('gamma_delta_T', dict(TRGC1=-.2, TRGC2=-.2))
    b[ci['gamma_delta_T']] -= .8
    add('CD4_naive_T', dict(CCR7=.15, SELL=.15, TCF7=.1))
    b[ci['CD8_naive_T']] += .15
    b[ci['CD4_TEM']] -= .3

    # Require T-receptor support before letting shared cytotoxic programs
    # override an NK identity.
    hinge(dict(CD3D=-1.0, CD3E=-1.0, CD3G=-.75, TRAC=-.5,
               TRBC1=-.25, TRBC2=-.25), 3.0, {name: -1.5 for name in T})
    add('gamma_delta_T', dict(TRBC1=-.8, TRBC2=-.8))
    hinge(dict(FCGR3A=1.0), -1.0, {'NK_CD56bright': -1.0})
    hinge(dict(FGFBP2=1.0), -1.0, {'NK_CD56bright': -.8})
    add('NK_CD56bright', dict(SELL=.35, LTB=.3))
    b[ci['NK_CD56bright']] -= .5
    add('MAIT', dict(IL18RAP=.5, **{'TRAV1-2': .5}, SLC4A10=.5,
                     KLRB1=-.2, CCR6=-.3))
    add('Treg', dict(TRDC=-.6, TRGC1=-.6, TRGC2=-.6, IL7R=-.3,
                     FOXP3=.5, RTKN2=.5, IKZF4=.3, LEF1=.1))
    b[ci['Treg']] += 1.2
    add(['CD4_naive_T', 'CD8_naive_T'], dict(NELL2=.4, PASK=.3,
                                           TCF7=.15, LEF1=.15))
    b[ci['CD4_naive_T']] -= .5
    b[ci['CD8_naive_T']] -= .5
    add('cDC2', dict(CD1C=.3, FCER1A=.3, FLT3=.6, CD1E=.3))
    b[ci['cDC2']] += .5
    b[ci['CD16_monocyte']] += .5

    add('gamma_delta_T', dict(TRBC1=.4, TRBC2=.4))
    add('NK_CD56bright', dict(NCAM1=.7, TCF7=.3))
    b[ci['NK_CD56bright']] -= 1.3
    hinge(dict(KLRB1=1.0), -2.0, {'MAIT': 1.0})
    add('MAIT', dict(GNLY=-.35, FGFBP2=-.4))
    b[ci['MAIT']] -= .8
    add(['CD4_naive_T', 'CD8_naive_T'], dict(NELL2=-.4, PASK=-.3,
                                           TCF7=-.15, LEF1=-.15))
    b[ci['CD4_naive_T']] += .5
    b[ci['CD8_naive_T']] += .8
    b[ci['CD4_TEM']] -= .2

    # Regulatory cells: restore the broader regulatory program while retaining
    # strong penalties for gamma-delta identity. A single specific regulatory
    # marker can be informative despite dropout of its partner.
    W0[ci['Treg']] = 0.0
    for out in hidden_outputs:
        out[ci['Treg']] = 0.0
    b[ci['Treg']] = 2.6
    add('Treg', dict(CD3D=1.1, CD3E=1.0, CD3G=.6, TRAC=1.0,
                     TRBC1=.5, TRBC2=.5, CD247=.3, LYZ=-.8, LST1=-.8,
                     MS4A1=-.8, CD79A=-.5, CD4=.65, CD8A=-.6, CD8B=-.9,
                     IL2RA=2.5, FOXP3=5.75, CTLA4=1.6, IKZF2=1.7,
                     RTKN2=3.35, TIGIT=.8, TNFRSF18=.95, TNFRSF4=.65,
                     IL7R=-.5, GZMK=-.5, LEF1=.3, CCR7=.3, TCF7=.3,
                     SELL=.1, NKG7=-.4, CCL5=-.3, TRDC=-1.25,
                     TYROBP=-.4, FCER1G=-.3, TRGC1=-1.4, TRGC2=-1.4,
                     CCR8=.7, LAYN=.5, LRRC32=.7, IKZF4=.6, FCRL3=.6,
                     DUSP4=.4))
    hinge(dict(FOXP3=-1.0, RTKN2=-.8, IL2RA=-.5, IKZF2=-.25),
          1.5, {'Treg': -2.0})
    hinge(dict(CD3D=-1.0, CD3E=-1.0, CD3G=-.75, TRAC=-.5,
               TRBC1=-.25, TRBC2=-.25), 3.0, {'Treg': -1.5})
    b[ci['NK_CD56bright']] -= .6
    hinge(dict(KLRB1=1.0), -2.0, {'MAIT': .5})
    b[ci['MAIT']] -= .5

    # Remove superseded hidden rules and merge identical hinges. This changes
    # only the representation of the explicitly hand-written score functions.
    compact_weights, compact_biases, compact_outputs = [], [], []
    for row, offset, out in zip(hidden_weights, hidden_biases, hidden_outputs):
        if not np.any(out):
            continue
        for j, (old_row, old_offset) in enumerate(zip(compact_weights, compact_biases)):
            if offset == old_offset and np.array_equal(row, old_row):
                compact_outputs[j] += out
                break
        else:
            compact_weights.append(row)
            compact_biases.append(offset)
            compact_outputs.append(out.copy())
    return {'W0': W0, 'b': b,
            'W1': np.stack(compact_weights),
            'b1': np.array(compact_biases, dtype=np.float32),
            'W2': np.stack(compact_outputs, axis=1)}
