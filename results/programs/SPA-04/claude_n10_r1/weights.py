import numpy as np

# Marker-gene signatures for the three compartments of a Visium spot of breast cancer.
# Each signature score is a mean of log-normalised expression over marker genes
# (averaging over many genes damps the dropout noise of a single spot). Class logits are
# hand-set linear combinations of the signature scores.

# carcinoma cells: core pan-epithelial genes expressed by luminal and basal-like carcinoma
EPI_CORE = [
    "KRT8", "KRT18", "KRT19", "EPCAM", "CDH1", "CLDN4", "CLDN3", "CLDN7", "KRT7", "ELF3",
    "CD24", "S100A14", "SPINT2", "ESRP1", "RAB25", "PRSS8", "LSR", "MAL2", "TPD52", "ST14",
]
# subtype-dependent carcinoma genes (ER+/luminal, HER2 amplicon, basal-like, proliferation)
EPI_EXT = [
    "AGR2", "TFF3", "TFF1", "XBP1", "GATA3", "ESR1", "FOXA1", "SPDEF", "MUCL1", "SCGB2A2",
    "AZGP1", "ERBB2", "GRB7", "CCND1", "KRT23", "KRT17", "KRT5", "S100A2", "SLPI", "CRABP2",
    "MKI67", "TOP2A", "KRT81", "ANKRD30A",
]

STR = [  # fibroblasts, extracellular matrix, myofibroblasts and vessels of the stroma
    "COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL5A2", "COL6A1", "COL6A2", "COL6A3",
    "COL12A1", "COL14A1", "DCN", "LUM", "FBLN1", "FBLN2", "POSTN", "SFRP2", "SFRP4",
    "MMP2", "PDGFRB", "FBN1", "THY1", "AEBP1", "CTSK", "C7", "CFD", "MFAP5", "MFAP4",
    "MXRA8", "OGN", "SERPINF1", "CCDC80", "FAP", "ISLR", "PCOLCE", "ACTA2", "TAGLN",
    "MYL9", "CALD1", "SPARCL1", "IGFBP6", "ELN",
]

# lymphocytes in general (T cells, pan-leukocyte)
IMM_GEN = [
    "PTPRC", "CD3E", "CD3D", "CD2", "CD52", "CORO1A", "CD37", "CD48", "TRAC", "TRBC1",
    "TRBC2", "IL7R", "CXCR4", "RAC2", "LCK", "CD7", "CD27", "LAPTM5", "ARHGDIB", "CD69",
    "CD5", "CD6",
]
# lymphoid aggregates / tertiary lymphoid structures: B cells, follicular DC, HEV chemokines,
# naive/central-memory T cells
IMM_TLS = [
    "MS4A1", "CD79A", "CD79B", "CD19", "CD22", "BANK1", "FCER2", "TCL1A", "POU2AF1",
    "IGHM", "CR2", "FDCSP", "CXCL13", "CCL19", "CCL21", "LTB", "CCR7", "SELL", "HLA-DQA1",
    "PAX5", "CD83", "LAMP3",
]

# signature -> (list, weight inside the score)
SCORES = {
    "E": [(EPI_CORE, 0.6), (EPI_EXT, 0.4)],
    "S": [(STR, 1.0)],
    "L": [(IMM_GEN, 0.35), (IMM_TLS, 0.65)],
}
# class logit = sum over scores of coefficient * score, + bias
COEF = {
    "invasive_cancer": {"E": 1.5},
    "stroma": {"S": 1.0},
    "lymphocytes": {"L": 2.0, "E": -0.5},
}
BIAS = {"invasive_cancer": -0.65, "stroma": 0.0, "lymphocytes": 0.0}


def _score_vec(features, parts):
    idx = {g: i for i, g in enumerate(features)}
    v = np.zeros(len(features))
    for genes, w in parts:
        present = [idx[g] for g in genes if g in idx]
        if present:
            v[present] += w / len(present)
    return v


def build(features, classes):
    sv = {k: _score_vec(features, p) for k, p in SCORES.items()}
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    for k, c in enumerate(classes):
        for s, coef in COEF[c].items():
            W0[k] += coef * sv[s]
        b[k] = BIAS[c]
    return {"W0": W0, "b": b}
