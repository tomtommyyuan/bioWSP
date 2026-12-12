import numpy as np

# Marker-gene modules (gene -> relative weight inside the module). Each module score is the
# weighted mean of log-normalised expression of its genes. Class logits are hand-set linear
# combinations of module scores.
MODULES = {
    # lineage
    "B": {"MS4A1": 1, "CD79A": 1, "CD79B": 1, "BANK1": 1, "CD19": 1, "CD22": 1, "TCL1A": 0.7,
          "IGHM": 0.7, "IGHD": 0.7, "VPREB3": 1, "FCRLA": 1, "PAX5": 1, "CD74": 0.3, "HLA-DRA": 0.3},
    "MONO": {"CD14": 1.5, "LYZ": 1, "S100A8": 1, "S100A9": 1, "VCAN": 1, "FCN1": 1, "CST3": 1,
             "CSF1R": 1, "MNDA": 1, "S100A12": 1, "CTSS": 0.5, "MS4A6A": 0.7, "CD68": 0.5},
    # NK-specific genes (weights low for cytotoxic genes shared with CD8 TEMRA cells)
    "NK": {"GNLY": 0.4, "KLRF1": 1.5, "SH2D1B": 1.2, "SPON2": 0.3, "FGFBP2": 0.2, "PRF1": 0.3,
           "GZMB": 0.3, "KLRD1": 0.5, "NCAM1": 1, "NKG7": 0.3, "KLRC1": 0.7, "FCER1G": 1.2,
           "TYROBP": 1.2, "XCL1": 0.4, "AREG": 0.3, "CLIC3": 0.3, "IL2RB": 0.3,
           "TRDC": 0.5, "XCL2": 0.3, "SPINK2": 0.3},
    "T": {"CD3E": 1.5, "CD3D": 1.5, "CD3G": 1, "TRAC": 1, "TRBC1": 1, "TRBC2": 1, "CD5": 1,
          "CD6": 1, "CD28": 1, "BCL11B": 1, "CD4": 0.0},
    # T-cell subsets
    "CD8": {"CD8A": 0.6, "CD8B": 1.5, "NELL2": 0.3, "LINC02446": 0.3, "CD248": 0.2, "S100B": 0.2},
    "IL7R": {"IL7R": 1},
    "CD4": {"CD4": 1, "CD40LG": 0.8, "ANKRD55": 0.3, "TSHZ2": 0.3},
    "NAIVE": {"CCR7": 1, "LEF1": 1, "TCF7": 0.7, "SELL": 1, "NOSIP": 0.7, "LRRN3": 1, "SATB1": 0.5,
              "BACH2": 0.5, "PECAM1": 0.3, "MAL": 0.3, "SOX4": 0.3, "PIK3IP1": 0.3, "FHIT": 0.3},
    "MEM": {"S100A4": 1, "ANXA1": 1, "KLRB1": 1, "IL32": 0.7, "ITGB1": 1, "LGALS1": 0.7,
            "AHNAK": 0.7, "TIMP1": 0.7, "ANXA2": 0.7, "S100A11": 0.7, "VIM": 0.5, "CRIP1": 0.5,
            "LMNA": 0.5, "MAF": 0.5, "PRDM1": 0.5, "AQP3": 0.3, "GPR183": 0.3,
            "FAS": 0.5, "ICOS": 0.4, "CD58": 0.3, "CCR6": 0.4},
    "TREG": {"FOXP3": 2, "IL2RA": 1.5, "RTKN2": 1.5, "CTLA4": 1, "IKZF2": 1, "TIGIT": 0.7,
             "FANK1": 0.7, "DUSP4": 0.4, "LAYN": 0.4, "TNFRSF18": 0.4, "HACD1": 0.4,
             "FCRL3": 0.8, "LAIR2": 0.6, "AC133644.2": 0.5},
    "CTL": {"CCL5": 1, "GZMA": 1, "GZMK": 1, "GZMH": 1, "CST7": 1, "NKG7": 1},
    # terminal effector (TEMRA) genes: CD8 TEMRA are CD45RA+ so fall in the CD8_naive_T gate
    "TEMRA": {"GZMH": 1, "GNLY": 1, "FGFBP2": 1, "GZMB": 0.7, "PRF1": 0.7, "KLRD1": 0.5,
              "CX3CR1": 0.5, "ADGRG1": 0.5},
    # genes of NK cells absent from CD8 TEMRA (used only by the hidden gate)
    "NKSPEC": {"KLRF1": 1, "SH2D1B": 1, "NCAM1": 0.7, "FCER1G": 1, "KLRC1": 0.5, "XCL1": 0.3,
               "XCL2": 0.3, "SPINK2": 0.3},
}

# Hidden ReLU units: (module coefficients, bias) and their output weights per class.
# Unit 0: "TEMRA-like T cell" = effector genes AND T-cell genes AND NOT NK-specific genes.
HIDDEN = [
    ({"TEMRA": 1.0, "T": 1.5, "NKSPEC": -4.0}, -2.5,
     {"CD8_naive_T": 2.0, "CD4_memory_T": -0.5, "CD4_naive_T": -1.0}),
]

# class x module coefficient matrix
COEF = {
    "B_cell":        {"B": 4, "MONO": -1, "NK": -1, "T": -1.5},
    "CD14_monocyte": {"B": -1, "MONO": 3, "NK": -1, "T": -1.5},
    "NK_cell":       {"B": -1, "MONO": -1, "NK": 3.5, "T": -3},
    "CD4_memory_T":  {"B": -1, "MONO": -1, "NK": -3.5, "T": 3,
                      "CD4": 1.5, "CD8": -2, "MEM": 2, "NAIVE": -1.5, "CTL": 0.3, "IL7R": 0.3},
    # protein gate CD8+CD45RA+CD45RO- = naive CD8 plus CD8 TEMRA, so no penalty on effector genes
    "CD8_naive_T":   {"B": -1, "MONO": -1, "NK": -3.5, "T": 3,
                      "CD4": -1, "CD8": 4, "MEM": 0.0, "NAIVE": 0.5, "CTL": 0.3, "TEMRA": 0.8},
    "CD4_naive_T":   {"B": -1, "MONO": -1, "NK": -1.5, "T": 3,
                      "CD4": 1.5, "CD8": -2, "MEM": -1.5, "NAIVE": 1.5, "CTL": -1, "TREG": -2},
    "Treg":          {"B": -1, "MONO": -1, "NK": -1.5, "T": 3,
                      "CD4": 1.5, "CD8": -2, "MEM": 0.5, "NAIVE": -0.5, "CTL": -1.5, "TREG": 9,
                      "IL7R": -0.7},
}

BIAS = {"B_cell": 0.0, "CD14_monocyte": 0.0, "NK_cell": 0.0, "CD4_memory_T": -1.0,
        "CD8_naive_T": -1.5, "CD4_naive_T": 0.0, "Treg": -0.3}


def module_vectors(features):
    idx = {g: i for i, g in enumerate(features)}
    vecs = {}
    for m, genes in MODULES.items():
        v = np.zeros(len(features))
        present = {g: w for g, w in genes.items() if g in idx and w != 0}
        tot = sum(present.values())
        for g, w in present.items():
            v[idx[g]] = w / tot
        vecs[m] = v
    return vecs


def build(features, classes):
    vecs = module_vectors(features)
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    for ci, c in enumerate(classes):
        for m, a in COEF[c].items():
            W0[ci] += a * vecs[m]
        b[ci] = BIAS[c]
    out = {"W0": W0, "b": b}
    if HIDDEN:
        H = len(HIDDEN)
        W1 = np.zeros((H, len(features)))
        b1 = np.zeros(H)
        W2 = np.zeros((len(classes), H))
        for h, (mods, bias, outw) in enumerate(HIDDEN):
            for m, a in mods.items():
                W1[h] += a * vecs[m]
            b1[h] = bias
            for c, w in outw.items():
                W2[classes.index(c), h] = w
        out.update({"W1": W1, "b1": b1, "W2": W2})
    return out
