import numpy as np

# Hand-chosen marker panels (no fitting). Each panel score is the mean log-expression
# of its genes (a weighted mean when sub-panels are combined). The logits compare
# contrasts of panel scores against hand-set thresholds.

# Pan-epithelial / carcinoma genes that are strongly expressed in both luminal (ER+)
# and basal-like (TNBC) carcinomas.
EPI_CORE = ["KRT8", "KRT18", "KRT19", "KRT7", "EPCAM", "CDH1", "CLDN4", "CLDN3",
            "CLDN7", "ELF3", "SPINT2", "TACSTD2", "S100A14"]  # CD24 left out: also on B cells
# Luminal tumour genes (ER+ cancers); weighted lower since TNBC lacks them.
EPI_LUM = ["AGR2", "TFF1", "TFF3", "XBP1", "GATA3", "FOXA1", "SCGB2A2", "AZGP1", "MLPH"]
# Basal-like keratins (TNBC); weighted lower.
EPI_BAS = ["KRT17", "KRT5", "KRT6B", "KRT14", "KRT81", "KRT23"]

# Fibroblast / extracellular matrix genes.
STROMA = ["COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL6A1", "COL6A2", "COL6A3",
          "DCN", "LUM", "SPARC", "FN1", "BGN", "POSTN", "AEBP1", "FBLN1", "MFAP4",
          "C1R", "C1S", "SFRP2", "SFRP4", "PDGFRB", "PDGFRA", "THY1", "COL14A1",
          "MMP2", "PCOLCE", "SERPINF1", "CTSK", "IGFBP7", "MGP"]

# Lymphocyte aggregate / TLS genes: pan-leukocyte, T cell, B cell, naive/central memory,
# and TLS chemokines. Genes shared with macrophages (CD74, HLA-DRA) are left out.
LYMPH = ["PTPRC", "CD52", "CORO1A", "CD3E", "CD3D", "CD3G", "CD2", "CD247", "LCK",
         "TRBC2", "TRBC1", "TRAC", "CD5", "CD6", "IL7R", "CCR7", "SELL", "CD27",
         "CD48", "CXCR4", "CD37", "LTB", "CCL19", "CCL21", "CXCL13",
         "MS4A1", "CD79A", "CD79B", "CD19", "CD22", "BANK1", "FCMR", "TCL1A",
         "FCER2", "CR2", "POU2AF1", "SPIB", "PTPN7", "ARHGDIB", "RAC2", "LSP1"]
# Lymphoid aggregate / TLS-specific subset (B-cell follicle, naive/central-memory T cells,
# homing chemokines), extra weight: tumour-infiltrating lymphocytes are mostly effector T cells.
TLS = ["MS4A1", "CD79A", "CD79B", "CD19", "CD22", "BANK1", "FCMR", "TCL1A", "FCER2",
       "CR2", "CCL19", "CCL21", "CXCL13", "CCR7", "SELL", "LTB", "IL7R"]
# Immunoglobulins / plasma cells: present in lymphoid infiltrates but also diffusely
# in tumour stroma, so lower weight.
IG = ["IGKC", "IGHG1", "IGHG3", "IGHG4", "IGHA1", "IGHM", "IGLC2", "IGLC3",
      "JCHAIN", "MZB1"]

# Hand-set decision parameters.
W_LUM = 0.35       # relative weight of the luminal panel within the epithelial score
W_BAS = 0.25       # relative weight of the basal panel
A_EPI = 3.0        # slope of the cancer-vs-stroma contrast
K_ES = 0.40        # stromal score subtracted from the epithelial score
T_EPI = 0.55       # contrast value at which cancer and stroma tie
W_IG = 0.15        # relative weight of immunoglobulins within the lymphoid score
W_TLS = 0.0        # extra relative weight of the TLS subset (0.5 tried on dev: 0.614 vs 0.634; off)
A_LYM = 6.0        # slope of the lymphocytes-vs-stroma contrast (steeper: lymphoid signal
                   # should win over the epithelial spillover seen next to tumour nests)
K_LS = 0.25        # stromal score subtracted from the lymphoid score
T_LYM = 0.50       # contrast value at which lymphocytes and stroma tie
C_EPI_LYM = 1.5    # epithelial contrast penalty on the lymphocyte logit


def _panel(features, genes):
    idx = {g: i for i, g in enumerate(features)}
    v = np.zeros(len(features))
    present = [idx[g] for g in genes if g in idx]
    if present:
        v[present] = 1.0 / len(present)
    return v


def build(features, classes):
    n = len(features)
    epi = (_panel(features, EPI_CORE) + W_LUM * _panel(features, EPI_LUM)
           + W_BAS * _panel(features, EPI_BAS)) / (1.0 + W_LUM + W_BAS)
    stro = _panel(features, STROMA)
    lym = (_panel(features, LYMPH) + W_TLS * _panel(features, TLS)
           + W_IG * _panel(features, IG)) / (1.0 + W_TLS + W_IG)

    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), n))
    b = np.zeros(len(classes))

    # stroma is the reference logit (0)
    # invasive cancer: epithelial content beyond what stromal spillover explains
    W0[ci["invasive_cancer"]] = A_EPI * (epi - K_ES * stro)
    b[ci["invasive_cancer"]] = -A_EPI * T_EPI
    # lymphocytes: lymphoid content beyond the stromal background
    W0[ci["lymphocytes"]] = A_LYM * (lym - K_LS * stro)
    b[ci["lymphocytes"]] = -A_LYM * T_LYM
    # tumour-infiltrating lymphocytes sit among carcinoma cells; aggregates/TLS do not:
    # epithelial excess above the cancer threshold lowers the lymphocyte logit
    # (one ReLU hidden unit: h = relu(epi - K_ES*stroma - T_EPI); no effect below threshold)
    W1 = (epi - K_ES * stro)[None, :].copy()
    b1 = np.array([-T_EPI])
    W2 = np.zeros((len(classes), 1))
    W2[ci["lymphocytes"], 0] = -C_EPI_LYM

    if DIAG is not None:  # diagnostic binning of one contrast (not part of the final model)
        kind, lo, hi = DIAG
        d = (epi - K_ES * stro) if kind == "epi" else (lym - K_LS * stro)
        W0 = np.zeros((len(classes), n)); b = np.zeros(len(classes))
        W0[0] = 10 * d; b[0] = -10 * hi
        W0[1] = -10 * d; b[1] = 10 * lo
        return {"W0": W0, "b": b}

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}


DIAG = None
