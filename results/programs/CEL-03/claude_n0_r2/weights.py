"""Hand-written marker-gene classifier for 7 protein-defined PBMC types (no training).

Structure
---------
1. Lineage scores (weighted means of log-normalised marker genes):
     S_B  (B cells), S_M (classical monocytes), S_NK (NK-specific genes),
     S_T  (T-cell core genes), S_E (cytotoxic effector genes shared by NK and CD8 TEMRA).
   Each lineage logit = 6 * own score - penalties * other lineage scores.
   All four T-cell classes share the same T lineage logit L_T.
2. CD8 vs CD4: D84 = weighted sum(CD8 genes) - weighted sum(CD4 genes).
   CD8 logit gets +2.5*(D84-0.4), the three CD4 classes get -2.5*(D84-0.4).
3. CD4 memory vs naive: D = weighted sum(memory genes) - weighted sum(naive genes).
   Four hidden ReLU units give capped positive/negative parts of (D - t):
     memc = min(relu(D-t), 6), naivec = min(relu(t-D), 6).
   memory   += 0.5*memc
   naive    += 0.5*naivec
   Treg, CD8 += 0.5*(memc + naivec)  (= max of the two, so their decision does not depend on D)
4. Treg: R = weighted sum(Treg genes: FOXP3, RTKN2, IL2RA, ...) - 0.6*IL7R; Treg logit += R - 2.
"""
import numpy as np

# ---------------------------------------------------------------- gene sets
B_GENES = {
    'MS4A1': 1.0, 'CD79A': 1.0, 'CD79B': 0.8, 'CD19': 0.8, 'BANK1': 1.0, 'CD22': 0.8,
    'IGHM': 0.6, 'IGHD': 0.6, 'VPREB3': 0.6, 'FCRLA': 0.6, 'PAX5': 0.8, 'BLK': 0.6,
    'FCER2': 0.4, 'LINC00926': 0.5, 'FCRL1': 0.5, 'TNFRSF13C': 0.5, 'CD72': 0.4,
    'RALGPS2': 0.5, 'EBF1': 0.6, 'CR2': 0.3, 'TCL1A': 0.5, 'FCRL5': 0.2, 'BLNK': 0.4,
}
MONO_GENES = {
    'CD14': 1.0, 'LYZ': 1.0, 'S100A8': 1.0, 'S100A9': 1.0, 'VCAN': 1.0, 'FCN1': 1.0,
    'CSF3R': 0.6, 'MNDA': 0.8, 'CST3': 0.6, 'LGALS2': 0.5, 'CD36': 0.5, 'MS4A6A': 0.6,
    'CTSS': 0.6, 'SERPINA1': 0.5, 'CYBB': 0.4, 'CD68': 0.5, 'FPR1': 0.5, 'NCF2': 0.5,
    'PLBD1': 0.4, 'CLEC12A': 0.4, 'MAFB': 0.3, 'TYMP': 0.4, 'AIF1': 0.4, 'LST1': 0.3,
    'FCER1G': 0.3, 'TYROBP': 0.3, 'CEBPD': 0.4, 'CLEC7A': 0.3, 'KCTD12': 0.3,
}
NK_GENES = {  # NK-specific (low in CD8 TEMRA)
    'KLRF1': 1.0, 'SH2D1B': 0.8, 'NCAM1': 0.6, 'AKR1C3': 0.6, 'SPON2': 0.5,
    'MYOM2': 0.5, 'FCER1G': 0.7, 'TYROBP': 0.7, 'IL2RB': 0.4, 'CLIC3': 0.4,
    'KIR2DL4': 0.2, 'LINC00996': 0.0,
}
EFF_GENES = {  # cytotoxic program shared by NK and effector CD8
    'GNLY': 1.0, 'NKG7': 1.0, 'PRF1': 1.0, 'KLRD1': 1.0, 'GZMB': 0.8, 'CST7': 0.8,
    'CTSW': 0.8, 'GZMA': 0.6, 'FGFBP2': 0.6, 'GZMH': 0.5, 'CCL5': 0.4,
}
T_GENES = {
    'CD3D': 1.0, 'CD3E': 1.0, 'CD3G': 1.0, 'TRAC': 1.0, 'TRBC2': 0.3, 'CD5': 0.8,
    'CD6': 0.8, 'CD28': 0.6, 'BCL11B': 0.8, 'TRAT1': 0.6, 'IL7R': 0.4, 'LCK': 0.3,
}
# CD8 side also includes a few effector genes typical of CD8 TEMRA (CD45RA+, hence in the CD8 class)
# but rare in CD4 memory T cells, as a fallback when CD8A/CD8B drop out.
CD8_GENES = {'CD8B': 1.0, 'CD8A': 0.8, 'LINC02446': 0.3, 'CRTAM': 0.2, 'S100B': 0.2,
             'GZMH': 0.3, 'FGFBP2': 0.2, 'PRF1': 0.2, 'GNLY': 0.1}
CD4_GENES = {'CD4': 1.0, 'CD40LG': 0.6, 'ANKRD55': 0.3, 'MAL': 0.2, 'TSHZ2': 0.2}
NAIVE_GENES = {
    'CCR7': 1.0, 'LEF1': 1.0, 'SELL': 0.8, 'TCF7': 0.5, 'NOSIP': 0.5, 'PIK3IP1': 0.6,
    'FHIT': 0.6, 'LRRN3': 0.6, 'SOX4': 0.4, 'PECAM1': 0.4, 'BACH2': 0.4, 'SATB1': 0.4,
    'CHI3L2': 0.4, 'ACTN1': 0.5, 'NELL2': 0.3, 'MAL': 0.3, 'TSHZ2': 0.3, 'PRKCA': 0.3,
}
MEM_GENES = {
    'S100A4': 1.0, 'ANXA1': 0.8, 'KLRB1': 0.6, 'ITGB1': 0.8, 'AQP3': 0.6, 'LGALS1': 0.5,
    'LGALS3': 0.4, 'VIM': 0.4, 'S100A11': 0.5, 'AHNAK': 0.4, 'IL32': 0.4, 'TIMP1': 0.4,
    'CCL5': 0.4, 'GZMK': 0.4, 'MAF': 0.3, 'CCR6': 0.3, 'LMNA': 0.3, 'EMP3': 0.3,
    'HOPX': 0.3, 'PRDM1': 0.3, 'CD58': 0.2, 'TNFRSF4': 0.2, 'CXCR3': 0.2, 'CCR4': 0.2,
    'SH3BGRL3': 0.2,
}
TREG_GENES = {
    'FOXP3': 2.0, 'RTKN2': 1.2, 'IL2RA': 1.2, 'CTLA4': 0.6, 'IKZF2': 0.8, 'LAIR2': 0.5,
    'FCRL3': 0.5, 'TNFRSF18': 0.3, 'DUSP4': 0.3, 'HACD1': 0.3, 'TIGIT': 0.3,
    'AC133644.2': 0.5, 'IL7R': -0.6,
}

D_THRESH = 1.5      # memory-minus-naive score threshold (between my expected naive ~-2.5 and memory ~3..7)
D_CAP = 6.0         # cap on |D - t| contribution
TREG_THRESH = 2.0   # Treg score threshold (expected Treg ~3.8, conventional CD4 ~-0.5)
CD8_THRESH = 0.4    # CD8-minus-CD4 threshold (expected CD8 ~2, CD4 ~-0.8)


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    G = len(features)

    def vec(genes, mean=False):
        v = np.zeros(G)
        present = {g: w for g, w in genes.items() if g in idx}
        for g, w in present.items():
            v[idx[g]] += w
        if mean:
            s = sum(abs(w) for w in present.values())
            if s > 0:
                v /= s
        return v

    sB, sM, sNK = vec(B_GENES, True), vec(MONO_GENES, True), vec(NK_GENES, True)
    sT, sE = vec(T_GENES, True), vec(EFF_GENES, True)
    d84 = vec(CD8_GENES) - vec(CD4_GENES)
    dmem = vec(MEM_GENES) - vec(NAIVE_GENES)
    rtreg = vec(TREG_GENES)

    # lineage logits
    LB = 6 * sB - 1.5 * (sM + sT + sNK)
    LM = 6 * sM - 1.5 * (sB + sT + sNK)
    LNK = 6 * sNK + 0.5 * sE - 3.0 * sT - 1.5 * (sB + sM)
    LT = 6 * sT - 3.0 * sNK - 1.5 * (sB + sM)

    c = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), G))
    b = np.zeros(len(classes))

    W0[c['B_cell']] = LB
    W0[c['CD14_monocyte']] = LM
    W0[c['NK_cell']] = LNK
    # extra NK-specific penalty on CD8 offsets the effector genes inside d84
    W0[c['CD8_naive_T']] = LT + 2.5 * d84 - 2.0 * sNK
    b[c['CD8_naive_T']] = -2.5 * CD8_THRESH
    for k in ('CD4_memory_T', 'CD4_naive_T', 'Treg'):
        W0[c[k]] = LT - 2.5 * d84
        b[c[k]] = 2.5 * CD8_THRESH
    W0[c['Treg']] += rtreg
    b[c['Treg']] -= TREG_THRESH

    # hidden layer: capped positive / negative parts of (D - t)
    W1 = np.stack([dmem, dmem, -dmem, -dmem])
    b1 = np.array([-D_THRESH, -D_THRESH - D_CAP, D_THRESH, D_THRESH - D_CAP])
    W2 = np.zeros((len(classes), 4))
    memc = np.array([0.5, -0.5, 0.0, 0.0])
    naic = np.array([0.0, 0.0, 0.5, -0.5])
    W2[c['CD4_memory_T']] = memc
    W2[c['CD4_naive_T']] = naic
    W2[c['Treg']] = memc + naic
    W2[c['CD8_naive_T']] = memc + naic

    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
