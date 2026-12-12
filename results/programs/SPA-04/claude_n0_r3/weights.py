import numpy as np

# ---------------------------------------------------------------------------
# Hand-written marker-signature classifier for breast-cancer Visium spots.
#
# Each compartment gets a signature score: a weighted mean over marker genes of
#     x_g / ln(1 + lam_g)
# where lam_g is my prior guess of the gene's expression (UMIs per 10k) in a
# spot made purely of the cell type the gene marks.  A spot made only of that
# cell type therefore scores about 1, a spot without it scores near 0, and the
# score grows (log-like) with the fraction of the spot the cell type occupies.
# The three scores E (carcinoma epithelium), S (fibroblast/ECM/vessel stroma)
# and L (lymphocytes / TLS) are combined linearly into the three logits.
# ---------------------------------------------------------------------------

# (gene, lam per 10k in the pure compartment, weight)
EPI = [
    # generic simple-epithelium / carcinoma genes, shared by luminal and basal tumours
    ("KRT8", 60, 1.0), ("KRT18", 60, 1.0), ("KRT19", 80, 1.0), ("KRT7", 30, 1.0),
    ("EPCAM", 6, 1.0), ("CLDN4", 15, 1.0), ("CLDN3", 6, 0.7), ("CLDN7", 10, 1.0),
    ("ELF3", 8, 1.0), ("CD24", 25, 1.0), ("SPINT2", 10, 1.0), ("S100A14", 10, 1.0),
    ("MAL2", 4, 0.8), ("CDH1", 5, 0.8), ("ESRP1", 2, 0.6), ("RAB25", 3, 0.6),
    ("PRSS8", 3, 0.6), ("TACSTD2", 10, 0.8), ("PERP", 10, 0.8), ("TPD52", 5, 0.6),
    ("MUC1", 5, 0.6), ("KRT23", 5, 0.3),
    # luminal (ER+) tumour genes -- low weight because TNBC lacks them
    ("AGR2", 20, 0.35), ("TFF1", 20, 0.25), ("TFF3", 15, 0.3), ("XBP1", 20, 0.3),
    ("GATA3", 4, 0.3), ("FOXA1", 3, 0.25), ("SCGB2A2", 20, 0.25), ("MLPH", 4, 0.3),
    ("STARD10", 4, 0.3), ("AZGP1", 10, 0.25), ("ESR1", 3, 0.2), ("CRABP2", 10, 0.2),
    # basal (TNBC) tumour genes -- low weight because ER+ lacks them
    ("KRT17", 20, 0.3), ("KRT5", 10, 0.2), ("KRT6B", 5, 0.2), ("KRT14", 10, 0.15),
    ("KRT81", 5, 0.2),
    # proliferation (cancer cells; small weight since germinal centres also cycle)
    ("MKI67", 2, 0.15), ("TOP2A", 3, 0.15),
]

STROMA = [
    ("COL1A1", 150, 1.0), ("COL1A2", 120, 1.0), ("COL3A1", 150, 1.0), ("DCN", 40, 1.0),
    ("LUM", 40, 1.0), ("SPARC", 50, 0.8), ("FBLN1", 15, 1.0), ("MMP2", 15, 1.0),
    ("COL5A1", 5, 0.6), ("COL5A2", 6, 0.6), ("COL6A3", 10, 0.8), ("COL6A1", 15, 0.6),
    ("COL6A2", 15, 0.6), ("PDGFRB", 4, 0.6), ("PDGFRA", 3, 0.6), ("SFRP2", 10, 0.6),
    ("SFRP4", 8, 0.6), ("MFAP5", 8, 0.7), ("MFAP4", 8, 0.7), ("C1S", 10, 0.7),
    ("C1R", 10, 0.7), ("AEBP1", 10, 0.7), ("FBN1", 5, 0.6), ("THY1", 5, 0.5),
    ("CTSK", 5, 0.5), ("VCAN", 8, 0.5), ("COL14A1", 4, 0.6), ("CCDC80", 5, 0.6),
    ("SERPINF1", 10, 0.6), ("OGN", 3, 0.5), ("FN1", 30, 0.5), ("POSTN", 20, 0.5),
    ("MYL9", 10, 0.4), ("TAGLN", 15, 0.4), ("ACTA2", 15, 0.4), ("MYH11", 5, 0.3),
    ("VWF", 5, 0.3), ("PECAM1", 3, 0.3), ("IGFBP7", 30, 0.4), ("SPARCL1", 15, 0.4),
    ("ELN", 5, 0.4), ("CFD", 20, 0.4), ("PTGDS", 10, 0.4), ("GSN", 20, 0.3),
]

LYMPH = [
    ("PTPRC", 15, 1.0), ("CD52", 30, 1.0), ("CORO1A", 15, 1.0), ("LTB", 40, 1.0),
    ("CD3E", 10, 1.0), ("CD3D", 10, 1.0), ("CD3G", 5, 0.6), ("CD2", 8, 1.0),
    ("CD247", 3, 0.5), ("CCL19", 30, 1.0), ("CCL21", 30, 0.8), ("CXCL13", 20, 0.8),
    ("MS4A1", 15, 1.0), ("CD79A", 20, 1.0), ("CD79B", 10, 0.8), ("CD19", 3, 0.6),
    ("CR2", 3, 0.5), ("FCER2", 3, 0.5), ("CD37", 15, 1.0), ("LCK", 4, 0.7),
    ("IL7R", 8, 0.8), ("CCR7", 8, 0.8), ("SELL", 6, 0.7), ("TRAC", 15, 1.0),
    ("TRBC2", 20, 1.0), ("TRBC1", 10, 0.6), ("CD48", 8, 0.8), ("RAC2", 15, 0.6),
    ("ARHGDIB", 20, 0.5), ("CD69", 15, 0.6), ("CD27", 5, 0.7), ("POU2AF1", 5, 0.7),
    ("BANK1", 3, 0.5), ("CD22", 2, 0.4), ("PAX5", 3, 0.5), ("TCL1A", 5, 0.5),
    ("FDCSP", 10, 0.4), ("CXCR4", 25, 0.7), ("TRAT1", 3, 0.5), ("CD5", 3, 0.5),
    ("CD6", 3, 0.5), ("CD7", 5, 0.5), ("ITK", 2, 0.4), ("SIT1", 3, 0.4),
    ("LY9", 2, 0.3), ("SPOCK2", 5, 0.4), ("TNFRSF13C", 2, 0.3), ("KLRB1", 5, 0.4),
    ("CD8A", 4, 0.5), ("CCL5", 15, 0.4), ("GZMK", 5, 0.4), ("LAMP3", 3, 0.3),
    ("CIITA", 2, 0.3), ("CD74", 150, 0.2), ("HLA-DRA", 60, 0.2),
    # IgM marks naive / follicular B cells of aggregates more than the IgG/IgA plasma cells
    # scattered through tumour stroma (IGKC, IGHG*, JCHAIN deliberately left out)
    ("IGHM", 30, 0.4),
]

# Two evidence terms built from the scores:
#   D = E - 0.5*S + T_C   cancer evidence: epithelial signal relative to stroma signal
#                         (a relative score is robust to overall depth / scale errors);
#                         D > 0 roughly when carcinoma makes up more than ~10-15% of the spot.
#   Q = L - S + T_L       lymphocyte-vs-stroma evidence: lymphoid signal exceeds fibroblast signal.
# Logits:  cancer = A*D,  stroma = 0,  lymphocytes = B*Q - K*D
# so a spot is cancer whenever there is clear carcinoma signal (even inside a lymphocyte
# infiltrate, as the annotation "Invasive cancer + lymphocytes" counts as cancer), and otherwise
# lymphocytes vs stroma is decided by Q.
T_C, T_L = 0.10, 0.15
A, B, K = 10.0, 10.0, 5.0
#               E          S                L
M = np.array([[A,         -0.5 * A,         0.0],    # invasive_cancer
              [0.0,        0.0,             0.0],    # stroma
              [-K,         0.5 * K - B,     B]])     # lymphocytes
C = np.array([A * T_C, 0.0, B * T_L - K * T_C])


def signature(features, genes):
    idx = {g: i for i, g in enumerate(features)}
    v = np.zeros(len(features))
    total = 0.0
    for g, lam, w in genes:
        if g in idx:
            v[idx[g]] += w / np.log1p(lam)
            total += w
    return v / total


def build(features, classes):
    sigs = np.stack([signature(features, EPI),
                     signature(features, STROMA),
                     signature(features, LYMPH)])          # (3, G)
    order = {"invasive_cancer": 0, "stroma": 1, "lymphocytes": 2}
    rows = [order[c] for c in classes]
    W0 = (M @ sigs)[rows]
    b = C[rows]
    return {"W0": W0.astype(np.float64), "b": b.astype(np.float64)}
