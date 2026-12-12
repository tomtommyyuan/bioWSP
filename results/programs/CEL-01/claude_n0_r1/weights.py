"""Hand-written weights for 7-class PBMC classifier (CITE-seq protein-defined labels, RNA input).

Input x = ln(1 + 1e4 * count / total) per gene.

Structure
---------
* Linear part (W0): one *lineage* score per cell family, a weighted mean of
  canonical marker genes (B, CD14 monocyte, NK, T).  Every class gets
  LW * (score of its lineage).  NK additionally gets a penalty for
  T-cell-specific genes (CD3, TCR constant regions, CD5/CD6/CD28, BCL11B) so
  that CD45RA+ cytotoxic CD8 T cells (TEMRA; protein-labelled CD8_naive_T)
  are not called NK.
* Hidden layer: T-subtype units, each *gated* by the non-T lineage evidence
  (minus G * (B + mono + NK-specific score)), so that e.g. the
  high S100A4/ANXA1 of monocytes cannot push them into CD4 memory.
    - h_cd8 / h_cd4 : relu(+/- (CD8A, CD8B ...) - (CD4, CD40LG))
    - h_nai / h_mem : relu(+/- (naive markers - memory markers))
    - h_treg        : relu(FOXP3, IL2RA, CTLA4, RTKN2, IKZF2 ... - IL7R - threshold)
  CD8_naive_T receives h_nai + h_mem (= |naive-memory|) so that the
  naive/memory axis does not bias the CD4-vs-CD8 decision.
"""
import numpy as np

# ---------------------------------------------------------------- lineage markers
T_MARK = {  # T-cell specific (low in NK, B, mono)
    "CD3D": 1.5, "CD3E": 1.5, "CD3G": 1.0, "TRAC": 1.0, "TRBC1": 0.7, "TRBC2": 1.0,
    "CD5": 0.7, "CD6": 0.7, "CD28": 0.6, "BCL11B": 0.8, "TRAT1": 0.6, "TCF7": 0.4,
    "LEF1": 0.3, "IL7R": 0.3, "CD4": 0.0, "ITK": 0.3, "CD27": 0.2, "LAT": 0.2,
}
# genes defining T identity versus NK (penalised in NK logit)
T_SPEC = {"CD3D": 1.0, "CD3E": 1.0, "CD3G": 0.8, "TRAC": 0.8, "TRBC1": 0.5, "TRBC2": 0.8,
          "CD5": 0.6, "CD6": 0.6, "CD28": 0.5, "BCL11B": 0.7, "TRAT1": 0.5, "CD8B": 0.4}

B_MARK = {
    "MS4A1": 1.5, "CD79A": 1.5, "CD79B": 1.0, "CD19": 0.7, "CD22": 0.7, "BANK1": 1.0,
    "PAX5": 0.8, "TCL1A": 0.5, "VPREB3": 0.5, "FCRLA": 0.5, "IGHM": 0.7, "IGHD": 0.5,
    "BLK": 0.5, "LINC00926": 0.5, "RALGPS2": 0.5, "TNFRSF13C": 0.5, "EBF1": 0.7,
    "FCRL1": 0.4, "CD74": 0.3, "HLA-DQA1": 0.2, "IGKC": 0.3, "CD72": 0.3, "OSBPL10": 0.4,
    "CXCR5": 0.3, "CR2": 0.3, "FCRL2": 0.2, "FCRL5": 0.2, "COBLL1": 0.2, "SPIB": 0.2,
    "SWAP70": 0.2, "BLNK": 0.3, "STAP1": 0.2,
}
M_MARK = {
    "CD14": 1.5, "LYZ": 0.8, "S100A8": 1.0, "S100A9": 1.0, "VCAN": 1.2, "FCN1": 1.2,
    "CST3": 0.8, "MNDA": 1.0, "CSF3R": 0.8, "LST1": 0.4, "AIF1": 0.4, "SERPINA1": 0.8,
    "CD68": 0.6, "CTSS": 0.6, "MS4A6A": 0.8, "CD36": 0.8, "LGALS2": 0.6, "CPVL": 0.6,
    "FGL2": 0.4, "S100A12": 0.8, "CSTA": 0.8, "PLBD1": 0.6, "CLEC7A": 0.5, "FPR1": 0.5,
    "CYBB": 0.4, "TKT": 0.3, "SPI1": 0.5, "CEBPD": 0.5, "CLEC12A": 0.5, "PSAP": 0.3,
    "TYROBP": 0.2, "FCER1G": 0.2, "MS4A4A": 0.2, "TNFAIP2": 0.3, "CD300E": 0.2,
}
NK_MARK = {
    "KLRF1": 1.5, "SH2D1B": 1.0, "NCAM1": 0.7, "GNLY": 1.0, "NKG7": 0.8, "KLRD1": 1.0,
    "PRF1": 0.8, "FCER1G": 1.0, "TYROBP": 1.0, "SPON2": 0.8, "FGFBP2": 0.5, "CD160": 0.5,
    "KLRC1": 0.5, "IL2RB": 0.6, "CST7": 0.5, "GZMB": 0.6, "CTSW": 0.4, "MATK": 0.5,
    "HOPX": 0.4, "XCL1": 0.3, "XCL2": 0.3, "NCR1": 0.7, "CD247": 0.3, "S1PR5": 0.3,
    "MYOM2": 0.4, "AKR1C3": 0.4, "TTC38": 0.3, "PRSS23": 0.3, "IL18RAP": 0.3,
    "FCGR3A": 0.5, "SAMD3": 0.3, "KIR2DL1": 0.3, "KIR3DL1": 0.3, "TXK": 0.2,
}
# NK genes rarely expressed by (cytotoxic) T cells: used for gating T-subtype units
NK_SPEC = {"KLRF1": 1.5, "SH2D1B": 1.0, "NCAM1": 0.7, "FCER1G": 1.0, "TYROBP": 1.0,
           "NCR1": 0.7, "SPON2": 0.3}

# ---------------------------------------------------------------- T-subtype markers
CD8_MARK = {"CD8A": 1.0, "CD8B": 1.0, "CD8B2": 0.3, "LINC02446": 0.3}
CD4_MARK = {"CD4": 1.0, "CD40LG": 0.7}

NAIVE_MARK = {
    "CCR7": 0.8, "SELL": 0.6, "LEF1": 0.8, "TCF7": 0.4, "NOSIP": 0.4, "LDHB": 0.2,
    "PRKCA": 0.3, "BACH2": 0.3, "FHIT": 0.3, "SATB1": 0.2, "PECAM1": 0.2, "LRRN3": 0.2,
    "TSHZ2": 0.3, "MAL": 0.2, "NELL2": 0.1,
}
MEMORY_MARK = {
    "S100A4": 0.7, "ANXA1": 0.6, "S100A11": 0.4, "LGALS1": 0.4, "VIM": 0.3, "KLRB1": 0.5,
    "IL32": 0.3, "GZMK": 0.3, "ITGB1": 0.4, "AHNAK": 0.3, "LMNA": 0.3, "PRDM1": 0.2,
    "MAF": 0.3, "CRIP1": 0.2, "TIMP1": 0.2, "SH3BGRL3": 0.2, "EMP3": 0.2, "PLP2": 0.2,
    "CCR6": 0.3, "RORA": 0.2, "CCL5": 0.2,
}
TREG_MARK = {
    "FOXP3": 1.5, "IL2RA": 1.0, "CTLA4": 0.6, "RTKN2": 0.8, "IKZF2": 0.6, "TIGIT": 0.3,
    "F5": 0.4, "LAYN": 0.4, "TNFRSF18": 0.3, "TNFRSF4": 0.2, "BATF": 0.2, "DUSP4": 0.2,
    "CCR8": 0.2, "IL7R": -0.5,
}

# ---------------------------------------------------------------- hyper-parameters
LW = 6.0        # lineage score weight
NK_TPEN = 4.0   # NK logit penalty * T-specific score
G = 3.0         # gate strength for T-subtype units
K8 = 2.5        # CD8 unit -> CD8 logit
K4 = 1.5        # CD4 unit -> CD4 logits
C84 = 0.4       # offset on CD8-minus-CD4 axis
A_NM = 2.0      # naive/memory unit weight
C_NM = -0.8     # offset on naive-minus-memory axis (memory genes such as VIM, IL32,
                # S100A4 are also present at lower level in naive cells, so the axis
                # is centred below zero)
K_R = 3.0       # Treg unit weight
C_R = 0.9       # Treg threshold


def _vec(idx, d, n, norm=True):
    v = np.zeros(n)
    tot = sum(abs(w) for w in d.values()) if norm else 1.0
    for g, w in d.items():
        if g in idx:
            v[idx[g]] += w / tot
    return v


def build(features, classes):
    n = len(features)
    idx = {g: i for i, g in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}

    sT = _vec(idx, T_MARK, n)
    sB = _vec(idx, B_MARK, n)
    sM = _vec(idx, M_MARK, n)
    sNK = _vec(idx, NK_MARK, n)
    sTspec = _vec(idx, T_SPEC, n)
    sNKspec = _vec(idx, NK_SPEC, n)

    W0 = np.zeros((len(classes), n))
    b = np.zeros(len(classes))
    W0[ci["B_cell"]] = LW * sB
    W0[ci["CD14_monocyte"]] = LW * sM
    W0[ci["NK_cell"]] = LW * sNK - NK_TPEN * sTspec
    for c in ("CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg"):
        W0[ci[c]] = LW * sT

    gate = G * (sB + sM + sNKspec)

    # unnormalised sums for subtype axes
    d84 = _vec(idx, CD8_MARK, n, norm=False) - _vec(idx, CD4_MARK, n, norm=False)
    nai = _vec(idx, NAIVE_MARK, n)
    mem = _vec(idx, MEMORY_MARK, n)
    nm = 3.0 * (nai - mem)  # roughly in units of log-expression
    treg = _vec(idx, TREG_MARK, n, norm=False)

    units = []  # (weight row, bias, {class: out weight})
    units.append((d84 - gate, -C84, {"CD8_naive_T": K8}))
    units.append((-d84 - gate, C84, {"CD4_memory_T": K4, "CD4_naive_T": K4, "Treg": K4}))
    # CD8_naive_T and Treg get |naive - memory| so this axis only separates
    # CD4 naive from CD4 memory (Treg protein gate ignores CD45RA/RO).
    units.append((nm - gate, -C_NM, {"CD4_naive_T": A_NM, "CD8_naive_T": A_NM, "Treg": A_NM}))
    units.append((-nm - gate, C_NM, {"CD4_memory_T": A_NM, "CD8_naive_T": A_NM, "Treg": A_NM}))
    units.append((treg - gate, -C_R, {"Treg": K_R}))

    H = len(units)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((len(classes), H))
    for h, (row, bias, outs) in enumerate(units):
        W1[h] = row
        b1[h] = bias
        for c, w in outs.items():
            W2[ci[c], h] = w

    # mild priors: CD8 needs positive CD8 evidence; Treg is rare
    b[ci["CD8_naive_T"]] = -0.3
    b[ci["Treg"]] = -0.3

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
