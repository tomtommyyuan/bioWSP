import numpy as np

# Hand-chosen marker genes (no data were used). Each signature score is the mean
# log-normalised expression of its genes (weight per gene, normalised to sum 1).

# Carcinoma / luminal + basal epithelium (normal glands and DCIS are excluded from
# the data, so epithelial transcripts under a spot indicate invasive cancer).
EPI = {
    # core epithelial, shared by ER+ and triple-negative tumours
    "EPCAM": 1.5, "KRT8": 1.5, "KRT18": 1.5, "KRT19": 1.5, "KRT7": 1.0,
    "CDH1": 1.0, "CLDN4": 1.0, "CLDN7": 1.0, "CLDN3": 0.7, "ELF3": 1.0,
    "SPINT2": 1.0, "S100A14": 1.0, "FXYD3": 0.7, "PRSS8": 0.7,
    "ESRP1": 0.7, "RAB25": 0.7, "TACSTD2": 0.7, "LAD1": 0.5, "MUC1": 0.7,
    "SPINT1": 0.7, "KRT23": 0.3, "MAL2": 0.7, "AZGP1": 0.3,
    # luminal / ER+  (GATA3: T cells; XBP1: plasma cells; CD24: B cells -> left out)
    "AGR2": 0.5, "TFF3": 0.5, "TFF1": 0.4, "ESR1": 0.3, "SCGB2A2": 0.3,
    # basal / triple-negative
    "KRT17": 0.4, "KRT6B": 0.3, "CDH3": 0.3, "KRT81": 0.3,
    # proliferation genes left out: germinal centres of TLS proliferate too
}

# Cancer-associated fibroblasts, ECM, vessels, smooth muscle (non-lymphoid stroma).
STR = {
    "COL1A1": 1.2, "COL1A2": 1.2, "COL3A1": 1.5, "DCN": 2.0, "LUM": 1.5,
    "SPARC": 0.7, "FN1": 0.3, "COL6A1": 1.0, "COL6A2": 1.0,
    "COL6A3": 1.0, "FBLN1": 1.5, "MMP2": 1.0, "PDGFRB": 0.7, "PDGFRA": 1.0,
    "SFRP2": 0.7, "SFRP4": 0.7, "AEBP1": 1.0,
    "CALD1": 0.7, "FBN1": 0.7, "CTSK": 0.5, "MFAP5": 1.0,
    "C1S": 1.0, "C1R": 1.0, "CXCL12": 0.7,
    "TAGLN": 0.5, "ACTA2": 0.5, "MYL9": 0.5, "VWF": 0.4, "PECAM1": 0.3,
    "SPARCL1": 0.5, "IGFBP7": 0.5, "FBLN2": 0.7, "PCOLCE": 0.7, "COL14A1": 0.7,
    "SERPINF1": 0.7, "MXRA8": 0.5,
    # quiescent / non-tumour-adjacent fibroblasts
    "CFD": 1.0, "C7": 0.7, "PI16": 0.5, "IGFBP6": 0.7, "ADH1B": 0.5,
    "GPX3": 0.5, "SCN7A": 0.5, "ABCA8": 0.5, "FBLN5": 0.5, "ELN": 0.5,
    "APOD": 0.7, "C3": 0.3, "GSN": 0.5, "PTGDS": 0.5,
}

# Activated cancer-associated-fibroblast / desmoplasia genes: highest right next to
# invasive carcinoma, so they count as (weak) evidence for the cancer compartment.
CAF = {
    "POSTN": 1.0, "COL11A1": 1.0, "COL10A1": 1.0, "MMP11": 1.0, "CTHRC1": 1.0,
    "FAP": 0.5, "THBS2": 0.5, "COL5A1": 0.5, "COL5A2": 0.3, "INHBA": 0.5,
    "SULF1": 0.5, "FN1": 0.5,
}

# Lymphocyte aggregates / tertiary lymphoid structures (T cells, B cells, HEV/FDC chemokines).
LYM = {
    # pan-lymphocyte (also present in infiltrated tumour, so moderate weights)
    "PTPRC": 1.0, "CD52": 0.7, "CD37": 0.7, "CORO1A": 0.7, "RAC2": 0.3,
    "CD48": 0.5, "CXCR4": 0.3, "CD69": 0.3,
    # T cells, esp. naive/central-memory T cells typical of aggregates/TLS
    "CD3E": 1.0, "CD3D": 1.0, "CD2": 0.7, "TRAC": 1.0, "TRBC2": 0.7,
    "CD247": 0.3, "LCK": 0.5, "IL7R": 1.0, "CCR7": 1.5, "SELL": 1.0,
    "CD27": 0.5, "CD7": 0.3, "CD6": 0.5, "LEF1": 0.5, "TCF7": 0.5,
    # B cells / follicles
    "MS4A1": 1.5, "CD79A": 1.2, "CD79B": 1.0, "CD19": 0.7, "CD22": 0.7,
    "BANK1": 0.7, "PAX5": 0.7, "FCER2": 0.7, "CR2": 0.7, "TCL1A": 0.7,
    "IGHM": 0.7, "IGHD": 0.5, "CD74": 0.0,
    # TLS / HEV / lymphoid chemokines
    "LTB": 1.5, "CCL19": 1.5, "CCL21": 1.2, "CXCL13": 0.5,
}

# Scale of the logit differences and decision thresholds (in units of signature means).
SCALE = 4.0
T_CS = 0.25  # cancer vs stroma: cancer if EPI - STR + K_CAF*CAF > T_CS
T_LS = -0.65 # lymphocytes vs stroma: lymph if LYM - STR - K_EPI*EPI > T_LS
K_EPI = 0.4   # extra epithelial penalty on the lymph logit (infiltrated cancer stays cancer)
K_CAF = 0.3   # weight of the activated-CAF signature on the cancer logit
# lymph vs cancer: lymph if LYM - (1+K_EPI)*EPI > T_LS - T_CS


def _sig(features, genes):
    idx = {g: i for i, g in enumerate(features)}
    v = np.zeros(len(features))
    for g, w in genes.items():
        if w > 0 and g in idx:
            v[idx[g]] += w
    s = v.sum()
    return v / s if s > 0 else v


def build(features, classes):
    e = _sig(features, EPI)
    s = _sig(features, STR)
    l = _sig(features, LYM)
    W0 = np.zeros((3, len(features)))
    b = np.zeros(3)
    ci = {c: i for i, c in enumerate(classes)}
    c, st, ly = ci["invasive_cancer"], ci["stroma"], ci["lymphocytes"]
    W0[c] = SCALE * (e - s + K_CAF * _sig(features, CAF))
    b[c] = -SCALE * T_CS
    W0[ly] = SCALE * (l - s)
    W0[ly] -= SCALE * K_EPI * e
    b[ly] = -SCALE * T_LS
    # stroma row stays zero (reference)
    return {"W0": W0, "b": b}
