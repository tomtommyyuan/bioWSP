import numpy as np

# Hand-written marker-gene classifier for 7 protein-defined PBMC types.
# logits = W0 @ x + b  (linear; every weight set by hand from known marker genes)
#
# Structure of each class logit:
#   lineage term  = LIN * mean(x over the class's lineage markers)
#                 - NEG * mean(x over each other lineage's markers)
#   subtype term  = sum of hand-set weights on T-cell subtype gene programmes
#                   (CD4 vs CD8, naive vs memory, effector/cytotoxic, Treg)

LINEAGE = {
    # T: genes in T cells but (mostly) not NK cells
    "T": ["CD3E", "CD3D", "CD3G", "TRAC", "TRBC1", "TRBC2", "CD5", "CD6", "CD28",
          "BCL11B", "CD27", "IL7R", "LEF1", "TCF7"],
    "NK": ["NKG7", "GNLY", "KLRD1", "KLRF1", "PRF1", "GZMB", "FCER1G", "TYROBP",
           "SPON2", "CST7", "CTSW", "SH2D1B", "IL2RB", "NCAM1", "FGFBP2"],
    "B": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1", "CD22", "PAX5", "TCL1A",
          "IGHM", "IGHD", "VPREB3", "FCRLA", "LINC00926", "BLK", "FCRL1", "TNFRSF13C",
          "CD72", "SPIB", "CD74", "HLA-DRA"],
    "M": ["CD14", "LYZ", "S100A8", "S100A9", "S100A12", "VCAN", "FCN1", "CSF3R",
          "MNDA", "CST3", "CTSS", "LGALS2", "CD68", "AIF1", "SERPINA1", "CYBB",
          "LST1", "MS4A6A", "CD36", "TYROBP", "FCER1G", "C1orf162"],
}

CLASS_LINEAGE = {
    "B_cell": "B", "CD14_monocyte": "M", "NK_cell": "NK",
    "CD4_memory_T": "T", "CD8_naive_T": "T", "CD4_naive_T": "T", "Treg": "T",
}

LIN = 6.0   # weight on own lineage mean
NEG = 3.0   # penalty on other lineage means

# ---- T-cell subtype programmes ----
CD4G = {"CD4": 1.0, "CD40LG": 1.0, "ANKRD55": 0.4, "TRAT1": 0.2}
CD8G = {"CD8A": 1.0, "CD8B": 1.0, "LINC02446": 0.4, "S100B": 0.3, "CD248": 0.3,
        "NELL2": 0.3}
NAIVE = {"CCR7": 0.6, "LEF1": 0.5, "SELL": 0.4, "TCF7": 0.3, "NOSIP": 0.2,
         "LRRN3": 0.4, "PIK3IP1": 0.3, "MAL": 0.3, "FHIT": 0.4, "SOX4": 0.2,
         "PRKCA": 0.3, "BACH2": 0.3, "TSHZ2": 0.3, "NUCB2": 0.2, "ADTRP": 0.2,
         "SATB1": 0.1}
# memory programme (shared by CD4 memory and, partly, effector CD8)
MEM = {"S100A4": 0.6, "ANXA1": 0.5, "KLRB1": 0.5, "AQP3": 0.3, "IL32": 0.2,
       "CCL5": 0.3, "GZMK": 0.4, "PRDM1": 0.2, "ITGB1": 0.4, "TIMP1": 0.3,
       "LMNA": 0.3, "MAF": 0.3, "CXCR6": 0.2, "RORA": 0.2, "TNFRSF4": 0.2,
       "CCR6": 0.3, "CCR4": 0.2, "ICOS": 0.2, "FAM129A": 0.2}
# helper-memory-specific subset (not in CD8 TEMRA)
MEMH = {"KLRB1": 0.5, "AQP3": 0.3, "MAF": 0.3, "TNFRSF4": 0.2, "CCR6": 0.3,
        "CCR4": 0.2, "ICOS": 0.2, "RORA": 0.2, "GZMK": 0.3}
# cytotoxic effector programme (NK, CD8 TEMRA; low in CD4 memory)
EFF = {"GNLY": 0.25, "NKG7": 0.15, "GZMB": 0.25, "GZMH": 0.25, "PRF1": 0.25,
       "FGFBP2": 0.25, "KLRD1": 0.2, "CST7": 0.15, "SPON2": 0.2, "GZMA": 0.1}
# Treg programme (FOXP3 strongest; CD25=IL2RA, RTKN2, IKZF2/Helios, CTLA4, GARP=LRRC32, ...)
TREG = {"FOXP3": 2.0, "IL2RA": 1.0, "RTKN2": 1.0, "CTLA4": 0.8, "IKZF2": 0.8,
        "LRRC32": 0.6, "FCRL3": 0.6, "LAIR2": 0.5, "TIGIT": 0.4, "HPGD": 0.4,
        "DUSP4": 0.3, "F5": 0.4, "TNFRSF18": 0.3, "IKZF4": 0.3, "ENTPD1": 0.2,
        "BATF": 0.2}
TREG_NEG = {"IL7R": -0.8, "CD40LG": -0.4, "KLRB1": -0.4, "CCL5": -0.3, "GZMK": -0.3}

# core TCR/CD3 transcripts: present in every T cell incl. CD8 TEMRA, absent from NK cells
# (protein NK definition requires CD3-). Penalised in the NK logit.
TCORE = {"CD3E": 1.0, "CD3D": 1.0, "CD3G": 0.8, "TRAC": 1.0, "TRBC1": 0.6,
         "TRBC2": 1.0, "CD8B": 0.8, "CD5": 0.5, "CD6": 0.5}

# genes higher in naive CD4 than naive CD8 T cells, and vice versa
CD4N = {"FHIT": 0.3, "MAL": 0.2, "TRABD2A": 0.4, "IL7R": 0.3, "TSHZ2": 0.2}
CD8N = {"RGS10": 0.2, "OXNAD1": 0.2, "CRTAM": 0.3, "DSC1": 0.2, "CHI3L2": 0.2}

SUBTYPE = {
    "NK_cell": [(TCORE, -1.0)],
    "CD4_memory_T": [(CD4G, 1.0), (CD8G, -1.5), (MEM, 1.0), (NAIVE, -0.5),
                     (TREG, -0.3), (EFF, -1.0), (CD4N, 0.7)],
    "CD4_naive_T": [(CD4G, 1.0), (CD8G, -1.5), (NAIVE, 1.0), (MEM, -0.6),
                    (TREG, -0.5), (EFF, -0.5), (CD4N, 1.0)],
    "CD8_naive_T": [(CD8G, 1.5), (CD4G, -1.5), (NAIVE, 0.8), (MEM, -0.6),
                    (MEMH, -0.5), (TREG, -0.5), (EFF, 0.8), (CD8N, 1.0)],
    "Treg": [(CD4G, 0.7), (CD8G, -1.5), (TREG, 1.0), (MEM, 0.7), (NAIVE, 0.3),
             (EFF, -1.0), (TREG_NEG, 1.0), (CD4N, 0.5)],
}

BIAS = {"B_cell": 0.0, "CD14_monocyte": 0.0, "NK_cell": 0.0, "CD4_memory_T": 0.3,
        "CD8_naive_T": 0.0, "CD4_naive_T": 0.0, "Treg": -1.0}


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    G, C = len(features), len(classes)
    W0 = np.zeros((C, G), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)

    def lin_vec(name):
        v = np.zeros(G)
        genes = [g for g in LINEAGE[name] if g in idx]
        for g in genes:
            v[idx[g]] += 1.0 / len(genes)
        return v

    lv = {k: lin_vec(k) for k in LINEAGE}

    for c, cls in enumerate(classes):
        own = CLASS_LINEAGE[cls]
        W0[c] += LIN * lv[own]
        for k in LINEAGE:
            if k != own:
                W0[c] -= NEG * lv[k]
        for genes, mult in SUBTYPE.get(cls, []):
            for g, w in genes.items():
                if g in idx:
                    W0[c, idx[g]] += mult * w
        b[c] = BIAS[cls]

    return {"W0": W0, "b": b}
