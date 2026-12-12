import numpy as np

# ---------------------------------------------------------------------------
# Hand-written marker-gene model (no training).
# Each "score" is a weighted mean of log-normalised expression of marker genes
# (weights normalised to sum to 1 over positive markers).  Class logits are
# hand-chosen linear combinations of these scores, so W0 = coef @ scores.
# ---------------------------------------------------------------------------

SCORES = {
    # ---- lineage scores ----
    "B": {
        "CD79A": 1.5, "CD79B": 1.0, "MS4A1": 1.5, "CD19": 1.0, "BANK1": 1.0,
        "CD22": 1.0, "PAX5": 1.0, "FCRLA": 1.0, "VPREB3": 0.8, "TCL1A": 0.8,
        "IGHM": 0.8, "IGHD": 0.8, "FCER2": 0.5, "CD72": 0.5, "BLK": 0.8,
        "FCRL1": 0.5, "TNFRSF13C": 0.5, "RALGPS2": 0.5, "LINC00926": 0.5,
        "CD37": 0.3, "HLA-DQA1": 0.3, "SPIB": 0.3,
    },
    "M": {
        "S100A8": 1.0, "S100A9": 1.0, "LYZ": 1.0, "CD14": 1.5, "VCAN": 1.5,
        "FCN1": 1.5, "MNDA": 1.0, "CSF3R": 1.0, "MS4A6A": 1.0, "SERPINA1": 0.8,
        "CTSS": 0.8, "LST1": 0.5, "CST3": 0.8, "CD36": 1.0, "CYBB": 0.8,
        "LGALS2": 0.8, "CD68": 0.5,"TYMP": 0.5, "CEBPD": 0.5,
        "PLBD1": 0.8, "CPVL": 0.5, "MS4A6A": 1.0, "KCTD12": 0.5, "CLEC7A": 0.5,
    },
    "NK": {
        "KLRF1": 2.0, "SH2D1B": 1.5, "NCAM1": 1.0, "NCR1": 1.0, "FCER1G": 1.0,
        "TYROBP": 1.0, "KIR2DL1": 0.4, "KIR2DL3": 0.4, "KIR2DL4": 0.4,
        "KIR3DL1": 0.4, "KIR3DL2": 0.4, "SPON2": 0.8, "GNLY": 1.0, "PRF1": 0.6,
        "KLRD1": 0.6, "IL2RB": 0.5, "CTSW": 0.3, "XCL1": 0.4, "XCL2": 0.4,
        "MYOM2": 0.5, "PRSS23": 0.3, "LINC00996": 0.0, "TXK": 0.2,
        "CD160": 0.3, "AREG": 0.4, "IGFBP7": 0.4,
    },
    "T": {
        "CD3D": 1.5, "CD3E": 1.5, "CD3G": 1.5, "TRAC": 1.5, "TRBC1": 0.8,
        "TRBC2": 1.0, "CD2": 0.8, "CD5": 1.0, "CD6": 1.0, "CD28": 0.8,
        "LCK": 0.5, "BCL11B": 1.0, "CD27": 0.5, "LAT": 0.4, "TRAT1": 0.8,
        "ITK": 0.3, "CD4": 0.0,
    },
    "NKSPEC": {
        "KLRF1": 1.5, "SH2D1B": 1.0, "NCR1": 0.8, "NCAM1": 0.8, "FCER1G": 0.8,
        "MYOM2": 0.4, "IGFBP7": 0.3, "AREG": 0.3, "TRDC": 0.0,
    },
    "CYTO": {
        "NKG7": 1.0, "GNLY": 1.0, "GZMB": 1.0, "GZMH": 1.0, "GZMA": 0.8,
        "PRF1": 1.0, "CST7": 0.8, "CCL5": 0.8, "FGFBP2": 1.0, "KLRD1": 0.6,
    },
    # ---- T-cell subtype scores ----
    "CD8": {"CD8A": 0.7, "CD8B": 1.3},
    "CD4": {"CD4": 1.0},
    "CD4X": {"CD40LG": 1.0},
    "CD8X": {"LINC02446": 0.6, "S100B": 0.4, "CRTAM": 0.4, "NELL2": 0.4},
    "NAIVE": {
        "CCR7": 1.0, "LEF1": 1.0, "SELL": 0.7, "LRRN3": 1.0, "TSHZ2": 0.6,
        "FHIT": 0.6, "NOSIP": 0.5, "PIK3IP1": 0.5, "BACH2": 0.5, "PECAM1": 0.3,
        "SOX4": 0.3, "MAL": 0.3, "TCF7": 0.4, "LDHB": 0.3,
        "ACTN1": 0.4, "SATB1": 0.3,
    },
    "MEM": {
        "S100A4": 1.0, "ANXA1": 1.0, "KLRB1": 1.0, "AQP3": 0.8, "ITGB1": 1.0,
        "IL32": 0.6, "LMNA": 0.6, "TIMP1": 0.6, "CRIP1": 0.4, "GZMK": 0.6,
        "S100A11": 0.4, "ANXA2": 0.5, "S100A10": 0.4, "LGALS3": 0.4,
        "LGALS1": 0.4, "CCR6": 0.5, "CCR4": 0.4, "CXCR3": 0.3, "MAF": 0.4,
        "PRDM1": 0.3, "GPR183": 0.3, "TNFRSF4": 0.3, "CD58": 0.3, "VIM": 0.3,
        "PLP2": 0.3, "SH3BGRL3": 0.3,
    },
    "TREG": {
        "FOXP3": 2.0, "RTKN2": 1.5, "IL2RA": 1.5, "IKZF2": 1.0, "CTLA4": 1.0,
        "LAIR2": 0.8, "FCRL3": 0.7, "TIGIT": 0.4, "TNFRSF18": 0.5,
        "DUSP4": 0.3, "AC133644.2": 0.5, "HACD1": 0.3, "CARD16": 0.0,
        "TNFRSF1B": 0.3, "CORO1B": 0.2, "BATF": 0.3,
    },
    "IL7R": {"IL7R": 1.0},
}

CLASS_COEF = {
    #               B    M    NK   T    CYTO CD8  CD4  NAIVE MEM TREG IL7R
    "B_cell":        {"B": 4.0},
    "CD14_monocyte": {"M": 4.0},
    "NK_cell":       {"NK": 4.5, "NKSPEC": 2.0, "CYTO": 1.0, "T": -2.5},
    "CD4_memory_T":  {"T": 3.0, "CD4": 1.0, "CD4X": 1.0, "CD8": -1.5, "MEM": 2.0, "NAIVE": -1.0},
    "CD8_naive_T":   {"T": 3.0, "CD8": 2.0, "CD8X": 1.0, "CD4": -1.0, "CYTO": 1.0},
    "CD4_naive_T":   {"T": 3.0, "CD4": 1.0, "CD4X": 1.0, "CD8": -1.5, "NAIVE": 2.0, "MEM": -1.0},
    "Treg":          {"T": 3.0, "CD4": 1.0, "CD4X": 1.0, "CD8": -1.5, "TREG": 7.0, "IL7R": -0.8,
                      "MEM": 0.5, "NAIVE": 0.5},
}

CLASS_BIAS = {
    "B_cell": 0.0, "CD14_monocyte": 0.0, "NK_cell": 0.0,
    "CD4_memory_T": 0.3, "CD8_naive_T": -0.4, "CD4_naive_T": 0.0, "Treg": 0.1,
}


def _score_vec(spec, idx, n):
    v = np.zeros(n, dtype=np.float64)
    pos = sum(w for w in spec.values() if w > 0)
    for g, w in spec.items():
        if g in idx and w != 0:
            v[idx[g]] += w / pos
    return v


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    n = len(features)
    svec = {k: _score_vec(s, idx, n) for k, s in SCORES.items()}
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    for ci, c in enumerate(classes):
        for k, coef in CLASS_COEF[c].items():
            W0[ci] += coef * svec[k]
        b[ci] = CLASS_BIAS[c]
    return {"W0": W0.astype(np.float32), "b": b.astype(np.float32)}
