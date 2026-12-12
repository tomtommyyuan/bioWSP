import numpy as np

# ---------------------------------------------------------------------------
# Hand-written marker programs (gene -> relative weight). Each program score is
# the weighted mean of log-normalised expression over its genes.
# ---------------------------------------------------------------------------
PROGRAMS = {
    # pan-T-cell (absent from NK, B, monocytes)
    "T": {"CD3D": 1.0, "CD3E": 1.0, "CD3G": 1.0, "TRAC": 1.0, "TRBC1": 0.7, "TRBC2": 1.0,
          "CD5": 0.7, "CD6": 0.7, "CD28": 0.7, "BCL11B": 0.7, "TRAT1": 0.7},
    "B": {"MS4A1": 1.5, "CD79A": 1.5, "CD79B": 1.0, "CD19": 1.0, "BANK1": 1.0, "CD22": 0.7,
          "IGHM": 1.0, "IGHD": 0.7, "IGKC": 0.7, "TCL1A": 0.7, "VPREB3": 0.7, "FCRLA": 0.7,
          "LINC00926": 0.7, "PAX5": 0.7, "BLK": 0.7, "TNFRSF13C": 0.7, "FCER2": 0.5},
    "Mono": {"LYZ": 1.5, "S100A8": 1.5, "S100A9": 1.5, "CD14": 1.0, "FCN1": 1.0, "VCAN": 1.0,
             "CST3": 1.0, "LGALS2": 0.7, "MNDA": 1.0, "CSF3R": 0.7, "S100A12": 1.0, "CD68": 0.7,
             "CTSS": 0.7, "AIF1": 0.5, "SERPINA1": 0.7, "MS4A6A": 0.7, "CEBPD": 0.5,
             "LST1": 0.5, "FPR1": 0.7, "CD36": 0.7},
    "NK": {"GNLY": 1.5, "NKG7": 1.5, "KLRD1": 1.0, "KLRF1": 1.2, "PRF1": 1.0, "GZMB": 1.0,
           "FGFBP2": 1.0, "SPON2": 1.0, "CST7": 0.7, "CTSW": 0.7, "SH2D1B": 0.7, "NCAM1": 0.7,
           "TYROBP": 0.7, "FCER1G": 0.5, "KLRC1": 0.5, "XCL2": 0.5, "XCL1": 0.5, "IL2RB": 0.5,
           "HOPX": 0.5, "GZMA": 0.7, "FCGR3A": 0.7, "AKR1C3": 0.7, "TRDC": 0.4},
    "CD8": {"CD8A": 1.5, "CD8B": 1.5, "CD8B2": 1.0, "LINC02446": 0.7, "CD248": 0.5, "S100B": 0.4},
    "CD4": {"CD4": 1.5, "CD40LG": 1.0, "ANKRD55": 0.5},
    "Naive": {"CCR7": 1.2, "SELL": 0.8, "LEF1": 1.0, "NOSIP": 0.5, "LRRN3": 0.7, "TSHZ2": 0.5,
              "FHIT": 0.5, "PRKCQ-AS1": 0.5, "MAL": 0.5, "BACH2": 0.5, "SATB1": 0.4,
              "PECAM1": 0.4, "SOX4": 0.4, "ACTN1": 0.5, "TCF7": 0.4, "NELL2": 0.4, "CR2": 0.3},
    "Mem": {"S100A4": 1.0, "ANXA1": 1.0, "KLRB1": 0.8, "ITGB1": 0.8, "AQP3": 0.6,
            "TIMP1": 0.5, "PRDM1": 0.4, "CCR6": 0.4, "LMNA": 0.6, "CCL5": 0.4, "GZMK": 0.4,
            "MAF": 0.4, "TNFRSF4": 0.3, "CD58": 0.3, "PTGER2": 0.3},
    "Treg": {"FOXP3": 3.0, "IL2RA": 2.0, "RTKN2": 2.0, "CTLA4": 1.0, "IKZF2": 1.2, "TIGIT": 0.5,
             "LAYN": 0.8, "F5": 0.8, "FCRL3": 0.6, "HPGD": 0.4, "LAIR2": 0.5},
    "IL7R": {"IL7R": 1.0},
}

PROG_ORDER = ["T", "B", "Mono", "NK", "CD8", "CD4", "Naive", "Mem", "Treg", "IL7R"]

# class x program coefficients
COEF = {
    #                 T    B   Mono  NK  CD8  CD4  Naive Mem  Treg IL7R
    "B_cell":        [-2,  4,  -2,  -2,  0,   0,   0,    0,   0,   0],
    "CD14_monocyte": [-2, -2,   4,  -2,  0,   0,   0,    0,   0,   0],
    "NK_cell":       [-2, -2,  -2,   4,  0,   0,   0,    0,   0,   0],
    "CD4_memory_T":  [3,  -2,  -2,  -2, -2,   1, -1.5,  1.5, -2,   0.5],
    "CD8_naive_T":   [3,  -2,  -2,  -2,  3,  -1,  0.5, -0.5, -2,   0],
    "CD4_naive_T":   [3,  -2,  -2,  -2, -2,   1,  1.5, -1.5, -2,   0.3],
    "Treg":          [3,  -2,  -2,  -2, -2,   1,  0,    0.75, 4,  -1],
}

BIAS = {"B_cell": 0.0, "CD14_monocyte": 0.0, "NK_cell": 0.0, "CD4_memory_T": 0.0,
        "CD8_naive_T": 0.0, "CD4_naive_T": 0.15, "Treg": 0.0}


def program_matrix(features):
    idx = {g: i for i, g in enumerate(features)}
    P = np.zeros((len(PROG_ORDER), len(features)))
    for k, name in enumerate(PROG_ORDER):
        genes = {g: w for g, w in PROGRAMS[name].items() if g in idx}
        tot = sum(genes.values())
        for g, w in genes.items():
            P[k, idx[g]] = w / tot
    return P


# Hidden unit: fires only when several Treg genes are co-detected (summed, not averaged,
# log-expression above a threshold of ~1 detected-gene unit).
TREG_SUM = {"FOXP3": 1.0, "RTKN2": 0.8, "IL2RA": 0.8, "IKZF2": 0.5, "CTLA4": 0.4,
            "LAYN": 0.4, "F5": 0.4, "FCRL3": 0.3, "LAIR2": 0.3, "TIGIT": 0.2}
# (adding IL7R -0.4 to this unit was tried on dev, eval 7, and lowered Treg recall)
TREG_THRESH = 1.0
TREG_OUT = {"Treg": 1.5, "CD4_memory_T": -0.5, "CD4_naive_T": -0.5}

# Hidden unit: co-detection of memory/effector-memory genes (rare in naive T cells).
MEM_SUM = {"S100A4": 1.0, "ANXA1": 0.8, "ITGB1": 0.8, "AQP3": 0.6, "KLRB1": 0.8, "LMNA": 0.5,
           "TIMP1": 0.4, "GZMK": 0.5, "CCL5": 0.4, "IL32": 0.4, "PRDM1": 0.3, "CCR6": 0.4}
MEM_THRESH = 1.5
MEM_OUT = {"CD4_memory_T": 0.6, "CD4_naive_T": -0.6}

# NOTE: the memory unit was tried on dev (eval 6) and hurt badly (memory genes are also
# co-detected in many naive cells), so only the Treg unit is used.
HIDDEN = [(TREG_SUM, TREG_THRESH, TREG_OUT)]


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    P = program_matrix(features)
    C = np.array([COEF[c] for c in classes], dtype=float)
    W0 = C @ P
    b = np.array([BIAS[c] for c in classes], dtype=float)

    H = len(HIDDEN)
    W1 = np.zeros((H, len(features)))
    b1 = np.zeros(H)
    W2 = np.zeros((len(classes), H))
    for h, (genes, thr, out) in enumerate(HIDDEN):
        for g, w in genes.items():
            if g in idx:
                W1[h, idx[g]] = w
        b1[h] = -thr
        for k, c in enumerate(classes):
            W2[k, h] = out.get(c, 0.0)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
