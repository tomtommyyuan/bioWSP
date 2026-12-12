import numpy as np

# Hand-written marker-score classifier (no training).
#   E = mean log-expression of pan-epithelial / carcinoma genes
#   S = mean log-expression of fibroblast / extracellular-matrix genes
#   L = mean log-expression of lymphocyte / tertiary-lymphoid-structure genes
# logits: invasive_cancer = E + B_CANCER, stroma = S, lymphocytes = L + B_LYMPH
# The cancer bias is generous because spots annotated "Invasive cancer" include
# cancer mixed with stroma or lymphocytes, so any clear epithelial signal wins.

EPITHELIAL = {
    # core luminal/simple epithelial keratins, expressed by ER+ and TNBC carcinoma
    "KRT8": 1.0, "KRT18": 1.0, "KRT19": 1.0, "KRT7": 0.8,
    "EPCAM": 1.0, "CLDN4": 1.0, "CLDN7": 1.0, "CLDN3": 0.6,
    "ELF3": 1.0, "CD24": 1.0, "SPINT2": 1.0, "CDH1": 0.8,
    "S100A14": 1.0, "MUC1": 0.7, "TACSTD2": 0.8, "FXYD3": 0.8,
    "PRSS8": 0.6, "LSR": 0.6, "RAB25": 0.6, "ESRP1": 0.5,
    "SPINT1": 0.6, "KRT23": 0.3, "AGR2": 0.4, "TFF3": 0.3,
    "MAL2": 0.5, "TMC5": 0.3, "CRB3": 0.4, "ERBB3": 0.4,
}

STROMAL = {
    "COL1A1": 1.0, "COL1A2": 1.0, "COL3A1": 1.0, "COL5A1": 0.8, "COL5A2": 0.8,
    "COL6A1": 0.8, "COL6A2": 0.8, "COL6A3": 0.8, "DCN": 1.0, "LUM": 1.0,
    "FBLN1": 1.0, "FBN1": 0.8, "MMP2": 1.0, "PDGFRB": 0.8, "PDGFRA": 0.6,
    "SFRP2": 0.6, "SFRP4": 0.6, "CTSK": 0.6, "AEBP1": 0.8, "MFAP4": 0.8,
    "MFAP5": 0.6, "COL14A1": 0.6, "POSTN": 0.8, "SPARC": 0.8, "C1S": 0.6,
    "C1R": 0.6, "SERPINF1": 0.8, "CCDC80": 0.6, "ISLR": 0.5, "OGN": 0.5,
    "FSTL1": 0.5, "COL12A1": 0.5, "THBS2": 0.5, "PCOLCE": 0.6,
}

LYMPHOID = {
    # pan-leukocyte / lymphocyte
    "PTPRC": 1.0, "CD52": 1.0, "CORO1A": 1.0, "CXCR4": 0.8, "ARHGDIB": 0.6,
    "LAPTM5": 0.6, "RAC2": 0.6, "CD37": 1.0, "CD48": 0.8, "HCLS1": 0.6,
    "PTPRCAP": 0.8, "CD53": 0.6, "LCP1": 0.5,
    # T cells
    "CD3E": 1.0, "CD3D": 1.0, "CD2": 1.0, "TRBC2": 1.0, "TRAC": 0.8,
    "IL7R": 0.8, "CCR7": 1.0, "SELL": 0.8, "CD69": 0.6, "CD27": 0.6, "CD7": 0.5,
    # B cells / follicles
    "MS4A1": 1.0, "CD79A": 1.0, "CD79B": 0.8, "CD19": 0.6, "CD22": 0.5,
    "BANK1": 0.5, "CR2": 0.4, "FCER2": 0.4, "POU2AF1": 0.6, "TCL1A": 0.4,
    # TLS chemokines / lymphotoxin
    "LTB": 1.0, "CCL19": 1.0, "CCL21": 1.0, "CXCL13": 0.8,
}

B_CANCER = 1.2
B_LYMPH = 0.7


def _score_row(features, weights):
    idx = {g: i for i, g in enumerate(features)}
    row = np.zeros(len(features), dtype=np.float64)
    present = {g: w for g, w in weights.items() if g in idx}
    tot = sum(present.values())
    for g, w in present.items():
        row[idx[g]] = w / tot  # weighted mean of log-expression
    return row


def build(features, classes):
    rows = {
        "invasive_cancer": _score_row(features, EPITHELIAL),
        "stroma": _score_row(features, STROMAL),
        "lymphocytes": _score_row(features, LYMPHOID),
    }
    bias = {"invasive_cancer": B_CANCER, "stroma": 0.0, "lymphocytes": B_LYMPH}
    W0 = np.stack([rows[c] for c in classes]) * 4.0
    b = np.array([bias[c] for c in classes], dtype=np.float64) * 4.0
    return {"W0": W0, "b": b}
