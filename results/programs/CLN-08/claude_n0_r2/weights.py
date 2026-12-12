import numpy as np

# Hand-set linear score: viral (interferon-stimulated genes) minus bacterial
# (neutrophil activation / emergency granulopoiesis) blood transcriptional programmes.
# Inputs are per-gene z-scores, so each module is an average of z-scores.

# Type I interferon-stimulated genes: the core host response to respiratory viruses.
VIRAL_ISG = [
    "IFI27", "IFI44L", "IFI44", "RSAD2", "ISG15", "MX1", "MX2", "OAS1", "OAS2",
    "OAS3", "OASL", "IFIT1", "IFIT2", "IFIT3", "IFIT5", "HERC5", "HERC6",
    "SIGLEC1", "LY6E", "USP18", "XAF1", "IFI6", "SERPING1", "LAMP3", "SPATS2L",
    "IFI35", "IRF7", "DDX58", "IFIH1", "DDX60", "RTP4", "EIF2AK2", "PLSCR1",
    "TRIM22", "STAT1", "EPSTI1", "CMPK2", "SAMD9L", "PARP9",
]
# Extra viral-up genes from cross-cohort viral-vs-bacterial meta-signatures (Sweeney 2016).
VIRAL_OTHER = ["JUP", "LAX1"]

# Bacterial infection: neutrophilia, left shift, granule proteins, acute-phase / IL-10-like genes.
BACTERIAL = [
    "HP", "MMP8", "MMP9", "LCN2", "CEACAM8", "LTF", "ARG1", "OLFM4", "CD177",
    "IL1R2", "ANXA3", "S100A12", "TCN1", "ORM1", "ALPL", "IL18R1", "SOCS3",
    "HK3", "TNIP1", "GPAA1", "CTSB", "CYP1B1", "TNFAIP6", "DYSF", "FFAR2",
]
# Lymphocyte / antigen-presentation genes: depressed in severe bacterial pneumonia/sepsis.
LYMPHOID = ["CD3E", "CD3D", "CCR7", "IL7R", "LCK", "FAIM3", "MS4A1", "HLA-DRA", "CD74"]

MODULE_WEIGHTS = [
    (VIRAL_ISG, 1.0),
    (VIRAL_OTHER, 0.15),
    (BACTERIAL, -0.6),
    (LYMPHOID, 0.2),
]


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    n = len(features)
    w = np.zeros(n, dtype=np.float64)
    for genes, total in MODULE_WEIGHTS:
        present = [idx[g] for g in genes if g in idx]
        if not present:
            continue
        for i in present:
            w[i] += total / len(present)

    ci = {c: k for k, c in enumerate(classes)}
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    # score = logits[viral] - logits[bacterial]; split the weight symmetrically.
    W0[ci["viral"]] = 0.5 * w
    W0[ci["bacterial"]] = -0.5 * w
    return {"W0": W0, "b": b}
