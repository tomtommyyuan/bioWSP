"""Hand-written marker-gene classifier for 7 protein-defined PBMC types.

Linear model: logits = W0 @ x + b. Every class logit is a weighted combination of
marker-gene "modules" (weighted sums of log-normalised expression). All weights are
set by hand from known immunology / scRNA-seq marker knowledge; nothing is fitted.
"""
import numpy as np

# ---------------------------------------------------------------- lineage modules
T_LINEAGE = {  # pan-T (absent/low in NK, B, monocytes)
    'CD3E': 1.0, 'CD3D': 1.0, 'CD3G': 0.8, 'TRAC': 0.8, 'TRBC1': 0.5, 'TRBC2': 0.6,
    'CD5': 0.6, 'CD6': 0.6, 'CD28': 0.5, 'BCL11B': 0.6, 'LCK': 0.3, 'CD27': 0.3,
    'TRAT1': 0.4, 'LDHB': 0.2, 'IL7R': 0.3, 'MAL': 0.3,
}
NK_LINEAGE = {
    'GNLY': 0.8, 'NKG7': 0.7, 'KLRF1': 1.2, 'KLRD1': 0.8, 'PRF1': 0.8, 'FCER1G': 0.5,
    'TYROBP': 0.5, 'SPON2': 0.8, 'SH2D1B': 1.0, 'FGFBP2': 0.6, 'GZMB': 0.6, 'CST7': 0.4,
    'CTSW': 0.3, 'TRDC': 0.5, 'NCAM1': 0.8, 'XCL1': 0.5, 'XCL2': 0.3, 'KIR2DL1': 0.5,
    'KIR2DL3': 0.5, 'KIR3DL1': 0.5, 'KIR2DL4': 0.5, 'IL2RB': 0.4, 'CD160': 0.4,
    'CLIC3': 0.5, 'FCGR3A': 0.6, 'MYOM2': 0.5, 'AKR1C3': 0.5, 'KLRC1': 0.4, 'GZMA': 0.3,
    'CD247': 0.3, 'CD7': 0.2,
}
B_LINEAGE = {
    'MS4A1': 1.2, 'CD79A': 1.2, 'CD79B': 0.8, 'CD19': 0.8, 'BANK1': 0.8, 'CD22': 0.6,
    'PAX5': 0.8, 'FCRLA': 0.6, 'VPREB3': 0.6, 'TCL1A': 0.5, 'IGHM': 0.5, 'IGHD': 0.5,
    'IGKC': 0.3, 'CD74': 0.2, 'HLA-DQA1': 0.2, 'LINC00926': 0.5, 'FCRL1': 0.5, 'SPIB': 0.4,
    'BLK': 0.6, 'TNFRSF13C': 0.5, 'CD72': 0.4, 'CR2': 0.3, 'RALGPS2': 0.4, 'FCER2': 0.3,
}
MONO_LINEAGE = {
    'CD14': 1.2, 'LYZ': 0.6, 'S100A8': 0.5, 'S100A9': 0.5, 'FCN1': 0.8, 'VCAN': 0.8,
    'CST3': 0.4, 'CSF3R': 0.6, 'MNDA': 0.6, 'CD68': 0.4, 'CTSS': 0.3, 'LST1': 0.2,
    'AIF1': 0.2, 'FCER1G': 0.2, 'TYROBP': 0.2, 'S100A12': 0.6, 'LGALS2': 0.4,
    'MS4A6A': 0.6, 'CD36': 0.6, 'CEBPD': 0.3, 'CEBPB': 0.3, 'SERPINA1': 0.4, 'FPR1': 0.5,
    'CYBB': 0.3, 'FCGR3A': -0.3,
}
# short "contamination guard" lists used as negatives in other classes
NK_GUARD = {'GNLY': 1.0, 'NKG7': 0.6, 'KLRF1': 1.0, 'PRF1': 0.6, 'FCER1G': 0.6,
            'TYROBP': 0.6, 'SPON2': 0.6, 'SH2D1B': 0.6, 'FGFBP2': 0.5, 'KLRD1': 0.5}
T_GUARD = {'CD3E': 1.0, 'CD3D': 1.0, 'CD3G': 0.6, 'TRAC': 0.6, 'BCL11B': 0.6, 'CD5': 0.4,
           'CD6': 0.4, 'CD28': 0.4, 'TRBC1': 0.3}
MONO_GUARD = {'LYZ': 0.4, 'S100A8': 0.4, 'S100A9': 0.4, 'FCN1': 0.6, 'CST3': 0.4,
              'CD14': 0.6, 'VCAN': 0.5, 'TYROBP': 0.3}
B_GUARD = {'MS4A1': 0.8, 'CD79A': 0.8, 'CD79B': 0.5, 'BANK1': 0.5, 'IGHM': 0.3,
           'CD74': 0.2}

# ---------------------------------------------------------------- T-subset modules
CD4_MOD = {'CD4': 1.0, 'CD40LG': 0.8, 'ANKRD55': 0.3}
CD8_MOD = {'CD8A': 1.5, 'CD8B': 1.5, 'CD8B2': 0.8, 'LINC02446': 0.8, 'S100B': 0.5,
           'NELL2': 0.4, 'CRTAM': 0.4}
MEMORY_MOD = {  # CD45RO+ (TCM + TEM) vs naive
    'S100A4': 0.6, 'ANXA1': 0.5, 'LGALS1': 0.4, 'KLRB1': 0.4, 'IL32': 0.4, 'ITGB1': 0.5,
    'AHNAK': 0.3, 'CRIP1': 0.3, 'VIM': 0.2, 'S100A11': 0.4, 'TIMP1': 0.3, 'SH3BGRL3': 0.2,
    'LMNA': 0.3, 'AQP3': 0.3, 'GZMK': 0.3, 'CCL5': 0.2, 'PLP2': 0.2, 'CD58': 0.2,
    'TNFRSF4': 0.2, 'CCR6': 0.3, 'HOPX': 0.2, 'MAF': 0.2, 'PRDM1': 0.2, 'CXCR3': 0.2,
    'ICOS': 0.2, 'KLRG1': 0.1, 'MYO1F': 0.2,
}
NAIVE_MOD = {
    'CCR7': 0.4, 'SELL': 0.3, 'LEF1': 0.4, 'TCF7': 0.2, 'NOSIP': 0.3, 'LRRN3': 0.5,
    'FHIT': 0.4, 'TSHZ2': 0.5, 'BACH2': 0.3, 'SATB1': 0.1, 'PECAM1': 0.3, 'SOX4': 0.3,
    'ADTRP': 0.3, 'NUCB2': 0.2, 'PRKCA': 0.2, 'PIK3IP1': 0.2, 'ACTN1': 0.2,
    'TRABD2A': 0.3, 'CHRM3-AS2': 0.2,
}
TREG_MOD = {
    'FOXP3': 2.5, 'IL2RA': 1.2, 'CTLA4': 1.0, 'RTKN2': 1.5, 'IKZF2': 0.8, 'TIGIT': 0.6,
    'FCRL3': 0.6, 'LAIR2': 0.6, 'HACD1': 0.3, 'F5': 0.4, 'TNFRSF18': 0.4, 'BATF': 0.3,
    'LAYN': 0.4, 'DUSP4': 0.2, 'CCR4': 0.2,
    'IL7R': -0.6,  # Tregs are CD127-low
}

# class -> list of (module, coefficient)
COMPOSITION = {
    'B_cell': [(B_LINEAGE, 1.0), (T_GUARD, -0.5), (MONO_GUARD, -0.3), (NK_GUARD, -0.3)],
    'CD14_monocyte': [(MONO_LINEAGE, 1.0), (T_GUARD, -0.5), (B_GUARD, -0.3),
                      (NK_GUARD, -0.2)],
    'NK_cell': [(NK_LINEAGE, 1.0), (T_GUARD, -0.8), (MONO_GUARD, -0.3), (B_GUARD, -0.3)],
    'CD4_memory_T': [(T_LINEAGE, 1.0), (NK_GUARD, -0.4), (MONO_GUARD, -0.4),
                     (B_GUARD, -0.4), (CD4_MOD, 1.0), (CD8_MOD, -1.0),
                     (MEMORY_MOD, 0.5), (NAIVE_MOD, -0.5)],
    # CD45RA+CD45RO- CD8 also contains TEMRA (cytotoxic, "memory-like" transcripts),
    # so this class leans on the CD8 module and only weakly on naive/NK-negative terms.
    'CD8_naive_T': [(T_LINEAGE, 1.0), (NK_GUARD, -0.1), (MONO_GUARD, -0.4),
                    (B_GUARD, -0.4), (CD4_MOD, -0.5), (CD8_MOD, 1.0),
                    (MEMORY_MOD, -0.2), (NAIVE_MOD, 0.2)],
    'CD4_naive_T': [(T_LINEAGE, 1.0), (NK_GUARD, -0.4), (MONO_GUARD, -0.4),
                    (B_GUARD, -0.4), (CD4_MOD, 1.0), (CD8_MOD, -1.0),
                    (MEMORY_MOD, -0.5), (NAIVE_MOD, 0.5)],
    'Treg': [(T_LINEAGE, 1.0), (NK_GUARD, -0.4), (MONO_GUARD, -0.4),
             (B_GUARD, -0.4), (CD4_MOD, 1.0), (CD8_MOD, -1.0),
             (MEMORY_MOD, 0.25), (NAIVE_MOD, -0.25), (TREG_MOD, 1.0)],
}

BIAS = {
    'B_cell': -2.0,
    'CD14_monocyte': -3.0,
    'NK_cell': -2.0,
    'CD4_memory_T': -1.25,
    'CD8_naive_T': -4.0,
    'CD4_naive_T': 1.25,
    'Treg': -4.75,
}


def build(features, classes):
    idx = {}
    for i, g in enumerate(features):
        idx.setdefault(g, i)
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    for c, name in enumerate(classes):
        for module, coef in COMPOSITION[name]:
            for gene, w in module.items():
                if gene in idx:
                    W0[c, idx[gene]] += coef * w
        b[c] = BIAS[name]
    return {'W0': W0, 'b': b}
