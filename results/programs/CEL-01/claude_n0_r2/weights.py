"""Hand-written classifier for 7 protein-defined PBMC types from scRNA-seq (log-normalised).

Structure (no training, every number below is a hand-set constant):

  * Non-T classes (B, CD14 monocyte, NK) get a purely linear lineage score
    (W0 rows): weighted sums of well-known marker genes, minus T-cell genes for NK.

  * T classes are scored through a hidden ReLU layer that is *gated* by a T-cell
    lineage score  G = 1.5*T - 2 - (non-T lineage penalty):
        u_k = relu(G + s_k)
    so subset markers (naive/memory/Treg/CD4/CD8) only count in cells that look like
    T cells.  Within T cells:
        c   = CD4-ness minus CD8-ness
        D   = naive score minus memory score
        t   = Treg score
        CD4_naive  : G + c + D - a*t
        CD4_memory : G + c - D - a*t
        CD8_naive  : G - c + |D| + b8        (CD45RA+ CD8 = naive + TEMRA, so no naive/memory preference)
        Treg       : G + c + |D| + k*t - cT  (Tregs can be naive- or memory-like)
    |D| is built from three more gated units: relu(G+D) + relu(G-D) - 2 relu(G).
"""
import numpy as np

# ----------------------------------------------------------------------------------------
# Lineage gene sets (gene: weight)
# ----------------------------------------------------------------------------------------
B_GENES = {
    "MS4A1": 1.5, "CD79A": 1.5, "CD79B": 1.2, "BANK1": 1.0, "CD19": 1.0, "CD22": 0.8,
    "IGHM": 0.6, "IGHD": 0.6, "TCL1A": 0.6, "VPREB3": 0.8, "FCRLA": 0.8, "LINC00926": 0.8,
    "SPIB": 0.4, "BLK": 0.8, "PAX5": 0.8, "TNFRSF13C": 0.6, "FCER2": 0.5, "FCRL1": 0.6,
    "FCRL5": 0.4, "CD72": 0.4, "IGKC": 0.25, "IGLC2": 0.15, "HLA-DQA1": 0.2, "CD74": 0.15,
    "RALGPS2": 0.4, "OSBPL10": 0.4, "AFF3": 0.3, "EBF1": 0.6, "COBLL1": 0.3,
}

MONO_GENES = {
    "LYZ": 0.8, "S100A8": 0.7, "S100A9": 0.7, "CD14": 1.5, "FCN1": 1.2, "VCAN": 1.2,
    "CST3": 0.6, "MNDA": 0.8, "LGALS2": 0.6, "CD68": 0.5, "CTSS": 0.5, "S100A12": 0.8,
    "SERPINA1": 0.5, "CSF3R": 0.5, "CYBB": 0.4, "MS4A6A": 0.6, "CD36": 0.6, "LST1": 0.3,
    "AIF1": 0.3, "TYMP": 0.4, "MPEG1": 0.4, "FGL2": 0.3, "CEBPD": 0.4, "FCER1G": 0.2,
    "TYROBP": 0.2, "CPVL": 0.4, "KCTD12": 0.3, "CD163": 0.4, "MAFB": 0.4, "PLBD1": 0.4,
    "CSF1R": 0.3, "NCF2": 0.3, "LRP1": 0.3,
}

NK_GENES = {
    "KLRF1": 1.5, "SH2D1B": 1.0, "NCAM1": 1.0, "FCER1G": 1.0, "TYROBP": 0.8, "AKR1C3": 0.6,
    "MYOM2": 0.4, "GNLY": 0.4, "NKG7": 0.4, "KLRD1": 0.5, "PRF1": 0.4, "FGFBP2": 0.3,
    "SPON2": 0.4, "CD160": 0.3, "KLRC1": 0.5, "XCL1": 0.4, "XCL2": 0.4, "IL2RB": 0.3,
    "TXK": 0.2, "CLIC3": 0.3, "KIR2DL4": 0.3, "KIR2DL1": 0.3, "KIR2DL3": 0.3, "KIR3DL1": 0.3,
    "KIR3DL2": 0.2, "GZMB": 0.3, "CST7": 0.3, "CTSW": 0.2, "IGFBP7": 0.3, "FCGR3A": 0.3,
    "SPTSSB": 0.2,
    # negative: T-cell receptor complex / T-only genes (separates NK from CD8 TEMRA)
    "CD3E": -1.0, "CD3D": -1.0, "CD3G": -0.7, "TRAC": -0.6, "TRBC1": -0.4, "TRBC2": -0.6,
    "CD8B": -1.0, "CD5": -0.5, "CD6": -0.5, "CD28": -0.5, "LYZ": -0.3,
}

# T-cell lineage
T_GENES = {
    "CD3E": 1.0, "CD3D": 1.0, "CD3G": 0.6, "TRAC": 0.8, "TRBC1": 0.6, "TRBC2": 0.8,
    "CD2": 0.4, "CD5": 0.5, "CD6": 0.5, "CD28": 0.5, "BCL11B": 0.5, "CD27": 0.3,
    "IL7R": 0.3, "LCK": 0.3, "TCF7": 0.3, "LEF1": 0.3, "CD8B": 0.3, "CD4": 0.2,
    "CD40LG": 0.3, "LAT": 0.2, "ITK": 0.2, "TRAT1": 0.4, "MAL": 0.2,
}
# genes of other lineages subtracted from the T gate
T_PENALTY = {
    "MS4A1": 0.7, "CD79A": 0.7, "CD79B": 0.5, "LYZ": 0.4, "CST3": 0.5, "FCN1": 0.6,
    "S100A9": 0.2, "KLRF1": 0.8, "FCER1G": 0.7, "SH2D1B": 0.7, "TYROBP": 0.3,
}

# CD4-ness (positive) vs CD8-ness (negative) among T cells
CD4C = {
    "CD4": 1.0, "CD40LG": 0.8, "ICOS": 0.3, "ANKRD55": 0.3, "TNFRSF4": 0.2,
    "MAL": 0.1, "TSHZ2": 0.2, "CD8B": -1.2, "CD8A": -1.0, "NELL2": -0.3, "CD248": -0.3,
    "LINC02446": -0.4, "S100B": -0.3, "GZMH": -0.4, "KLRD1": -0.2, "GNLY": -0.2,
    "FGFBP2": -0.2, "KLRK1": -0.2, "CRTAM": -0.1,
}

# naive minus memory (D)
NAIVE = {
    "CCR7": 0.8, "LEF1": 0.8, "SELL": 0.5, "TCF7": 0.4, "NOSIP": 0.4, "PIK3IP1": 0.4,
    "LRRN3": 0.5, "FHIT": 0.5, "BACH2": 0.4, "SATB1": 0.3, "PECAM1": 0.3, "SOX4": 0.3,
    "TRABD2A": 0.5, "ACTN1": 0.4, "NUCB2": 0.3, "CHI3L2": 0.3, "MAL": 0.3, "LDHB": 0.2,
    "SERINC5": 0.3, "CR2": 0.2, "TSHZ2": 0.2, "PRKCA": 0.2,
}
MEMORY = {
    "S100A4": 0.6, "ANXA1": 0.45, "KLRB1": 0.4, "LGALS1": 0.25, "AHNAK": 0.25, "S100A11": 0.25,
    "S100A10": 0.25, "ITGB1": 0.3, "CRIP1": 0.2, "GZMK": 0.3, "CCL5": 0.25, "GZMA": 0.2,
    "TIMP1": 0.2, "PRDM1": 0.2, "MAF": 0.2, "AQP3": 0.25, "LMNA": 0.2, "ANXA2": 0.25,
    "LGALS3": 0.2, "EMP3": 0.2, "IL32": 0.12, "VIM": 0.12, "S100A6": 0.12, "HOPX": 0.12,
    "CCR6": 0.2, "CXCR3": 0.12, "FAS": 0.12, "MYO1F": 0.12, "ID2": 0.12, "TNFRSF4": 0.12,
    "CD58": 0.12, "PLP2": 0.12, "SH3BGRL3": 0.06,
}

# Treg score
TREG = {
    "FOXP3": 2.0, "IL2RA": 1.2, "RTKN2": 1.0, "IKZF2": 0.8, "CTLA4": 0.8, "TIGIT": 0.5,
    "FCRL3": 0.5, "F5": 0.4, "HACD1": 0.4, "LAYN": 0.3, "CCR8": 0.4, "TNFRSF18": 0.4,
    "TNFRSF4": 0.2, "FANK1": 0.3, "DUSP4": 0.3, "BATF": 0.2, "LAIR2": 0.3, "ENTPD1": 0.3,
    "CCR4": 0.2,
}
# genes that argue *against* Treg (CD127 is the gating marker: Tregs are CD127-low);
# applied only to the Treg unit, not to the conventional CD4 penalty
TREG_NEG = {"IL7R": 0.8}

# within-T constants
A_TREG_PEN = 0.5   # a: Treg evidence subtracted from conventional CD4 classes
K_TREG = 1.0       # k: Treg evidence added to Treg
C_TREG = 2.5       # cT: Treg threshold -> Treg wins when (k+a)*t - 0.8*IL7R > cT
B_CD8 = 0.0        # no extra prior: missing CD8 transcripts already favour CD4
D_OFFSET = 0.0     # constant added to D
G_SCALE, G_OFFSET = 1.5, 2.0

# non-T biases (T classes have bias 0; their logits are >= 0)
BIAS = {"B_cell": -2.0, "CD14_monocyte": -3.0, "NK_cell": -2.0}


def _vec(d, idx, n):
    v = np.zeros(n)
    for g, w in d.items():
        if g in idx:
            v[idx[g]] += w
    return v


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    n = len(features)
    ci = {c: i for i, c in enumerate(classes)}
    K = len(classes)

    W0 = np.zeros((K, n))
    b = np.zeros(K)
    W0[ci["B_cell"]] = _vec(B_GENES, idx, n)
    W0[ci["CD14_monocyte"]] = _vec(MONO_GENES, idx, n)
    W0[ci["NK_cell"]] = _vec(NK_GENES, idx, n)
    for c, v in BIAS.items():
        b[ci[c]] = v

    gate = G_SCALE * _vec(T_GENES, idx, n) - _vec(T_PENALTY, idx, n)
    g0 = -G_OFFSET
    c4 = _vec(CD4C, idx, n)
    D = _vec(NAIVE, idx, n) - _vec(MEMORY, idx, n)
    d0 = D_OFFSET
    t = _vec(TREG, idx, n)

    rows, biases = [], []
    # 0..3: class units
    rows.append(gate + c4 + D - A_TREG_PEN * t); biases.append(g0 + d0)          # CD4 naive
    rows.append(gate + c4 - D - A_TREG_PEN * t); biases.append(g0 - d0)          # CD4 memory
    rows.append(gate - c4); biases.append(g0 + B_CD8)                            # CD8 (+|D|)
    rows.append(gate + c4 + K_TREG * t - _vec(TREG_NEG, idx, n))
    biases.append(g0 - C_TREG)                                                   # Treg (+|D|)
    # 4..6: |D| helpers
    rows.append(gate + D); biases.append(g0 + d0)
    rows.append(gate - D); biases.append(g0 - d0)
    rows.append(gate.copy()); biases.append(g0)

    W1 = np.stack(rows)
    b1 = np.array(biases)
    H = W1.shape[0]
    W2 = np.zeros((K, H))
    W2[ci["CD4_naive_T"], 0] = 1.0
    W2[ci["CD4_memory_T"], 1] = 1.0
    W2[ci["CD8_naive_T"], 2] = 1.0
    W2[ci["Treg"], 3] = 1.0
    for k in ("CD8_naive_T", "Treg"):
        W2[ci[k], 4] = 1.0
        W2[ci[k], 5] = 1.0
        W2[ci[k], 6] = -2.0

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
