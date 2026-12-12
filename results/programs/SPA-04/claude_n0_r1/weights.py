import numpy as np

# Hand-written signature model: three marker-gene scores, each the mean of the
# log-normalised expression over a curated gene set, combined linearly.
#
#   E = epithelial / carcinoma score   (luminal + basal keratins, adhesion, ER+ genes)
#   S = stromal score                   (fibroblast ECM, CAF, perivascular genes)
#   L = lymphoid score                  (T, B, TLS / lymph-node-like chemokines)
#
# Logits (all thresholds chosen from expected typical log1p(CP10k) levels):
#   cancer      = E
#   stroma      = S - 1.4                     -> cancer if E - S > -1.4
#   lymphocytes = 0.4*S + 2*L - E - 1.5       -> needs high L AND low E

EPI = {
    # pan-carcinoma epithelial genes (robust across ER+ and TNBC)
    "KRT8": 1.5, "KRT18": 1.5, "KRT19": 1.5, "EPCAM": 1.0, "CDH1": 1.0,
    "CLDN4": 1.0, "CLDN7": 1.0, "CLDN3": 0.7, "ELF3": 1.0, "SPINT2": 1.0,
    "KRT7": 1.0, "CD24": 1.0, "S100A14": 1.0, "MUC1": 0.8, "MAL2": 0.8,
    "PRSS8": 0.6, "RAB25": 0.6, "ESRP1": 0.6, "SPINT1": 0.7, "KRT23": 0.4,
    "AGR2": 0.6, "TFF3": 0.5, "TFF1": 0.4, "GATA3": 0.6, "ESR1": 0.4,
    "SCGB2A2": 0.4, "AZGP1": 0.4, "ERBB2": 0.5, "GRB7": 0.4, "TACSTD2": 0.7,
    "KRT17": 0.3, "KRT6B": 0.2, "FXYD3": 0.6, "LSR": 0.5, "CLDN1": 0.0,
    "ST14": 0.4, "TPD52": 0.5, "MLPH": 0.4, "CRABP2": 0.3, "SLC39A6": 0.3,
}

STR = {
    "COL1A1": 1.5, "COL1A2": 1.5, "COL3A1": 1.5, "DCN": 1.5, "LUM": 1.5,
    "SPARC": 1.0, "FN1": 0.7, "POSTN": 0.7, "IGFBP7": 0.7, "COL6A1": 0.8,
    "COL6A2": 0.8, "COL6A3": 1.0, "FBLN1": 1.0, "FBLN2": 0.7, "MMP2": 1.0,
    "PDGFRB": 0.7, "PDGFRA": 0.5, "FAP": 0.5, "VIM": 0.7, "SFRP2": 0.6,
    "SFRP4": 0.6, "MFAP4": 0.8, "MFAP5": 0.6, "PCOLCE": 0.8, "CCDC80": 0.8,
    "AEBP1": 0.8, "COL14A1": 0.6, "DPT": 0.7, "C7": 0.5, "CFD": 0.5,
    "SERPINF1": 0.7, "COL5A1": 0.7, "COL5A2": 0.7, "CTSK": 0.5, "THY1": 0.6,
    "MGP": 0.6, "ELN": 0.5, "C1S": 0.5, "C1R": 0.5, "PRRX1": 0.5,
    "TAGLN": 0.4, "MYL9": 0.4, "COL12A1": 0.5, "COL11A1": 0.4, "CTHRC1": 0.4,
    "SPON2": 0.0, "TIMP3": 0.4, "GSN": 0.4, "IGFBP5": 0.0,
}

LYM = {
    "PTPRC": 1.5, "CD3E": 1.2, "CD3D": 1.2, "CD2": 1.0, "CD52": 1.0,
    "CORO1A": 1.0, "LTB": 1.2, "CCL19": 1.2, "CCL21": 0.8, "CXCL13": 0.8,
    "MS4A1": 1.2, "CD79A": 1.0, "CD79B": 0.8, "CD19": 0.6, "CD37": 0.8,
    "SELL": 0.8, "CCR7": 1.0, "IL7R": 0.8, "TRBC2": 1.0, "TRAC": 0.8,
    "CXCR4": 0.8, "RAC2": 0.6, "ARHGDIB": 0.5, "CD48": 0.8, "LCK": 0.8,
    "CD27": 0.6, "CR2": 0.5, "FCER2": 0.5, "CD22": 0.6, "BANK1": 0.6,
    "POU2AF1": 0.6, "TCL1A": 0.4, "FDCSP": 0.4, "CD69": 0.5, "CD7": 0.5,
    "CD247": 0.5, "IKZF1": 0.4, "CD53": 0.6, "LCP1": 0.4, "HLA-DQA1": 0.0,
    "CD74": 0.3, "HLA-DRA": 0.3, "IGHM": 0.4, "CD5": 0.4, "CD6": 0.4,
    "TNFRSF13C": 0.4, "SPIB": 0.3, "LY9": 0.3, "CD8A": 0.4, "GZMK": 0.4,
}

T_STROMA = 1.4      # cancer vs stroma: cancer if E - S > -T_STROMA
# lymphocytes logit = LS*S + A_LYM*L - K_EPI*E + B_LYM
#   lymph vs stroma : A_LYM*L - (1-LS)*S - K_EPI*E + B_LYM + T_STROMA
#   lymph vs cancer : A_LYM*L + LS*S - (1+K_EPI)*E + B_LYM
A_LYM = 2.0
LS = 0.4
K_EPI = 1.0
B_LYM = -1.5


def _score_vector(features, genes):
    idx = {g: i for i, g in enumerate(features)}
    v = np.zeros(len(features))
    present = {g: w for g, w in genes.items() if g in idx and w > 0}
    tot = sum(present.values())
    for g, w in present.items():
        v[idx[g]] = w / tot
    return v


def build(features, classes):
    e = _score_vector(features, EPI)
    s = _score_vector(features, STR)
    l = _score_vector(features, LYM)
    rows = {
        "invasive_cancer": (e, 0.0),
        "stroma": (s, -T_STROMA),
        "lymphocytes": (LS * s + A_LYM * l - K_EPI * e, B_LYM),
    }
    W0 = np.stack([rows[c][0] for c in classes])
    b = np.array([rows[c][1] for c in classes])
    return {"W0": W0, "b": b}
