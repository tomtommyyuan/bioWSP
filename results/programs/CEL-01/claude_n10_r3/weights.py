import numpy as np

# ---------------------------------------------------------------------------
# Hand-written marker-gene model.
#
# Each "group" is a weighted average of log-normalised expression of marker
# genes (weights = my confidence in marker specificity / detectability).
# Class logits are hand-set linear combinations of the group scores; a small
# hidden layer gates the T-cell-subset evidence so that it only counts in cells
# that look like T cells (memory markers like S100A4/ANXA1 are also high in
# monocytes and NK cells).
# ---------------------------------------------------------------------------

GROUPS = {
    # lineage
    "B": {"MS4A1": 2, "CD79A": 2, "CD79B": 1.5, "BANK1": 1.5, "CD19": 1, "CD22": 1,
          "PAX5": 1, "IGHM": 1.5, "IGHD": 1, "TCL1A": 1, "VPREB3": 1, "FCRL1": 1,
          "FCRLA": 1, "SPIB": 1, "BLK": 1, "FCER2": 0.5, "LINC00926": 1,
          "TNFRSF13C": 1, "CD72": 0.5, "IGKC": 1},
    "MONO": {"CD14": 2, "LYZ": 2, "S100A8": 2, "S100A9": 2, "S100A12": 1.5, "FCN1": 2,
             "VCAN": 2, "CST3": 1, "CSF3R": 1, "MNDA": 1.5, "CTSS": 1, "LGALS2": 1,
             "CD68": 1, "FCER1G": 0.5, "TYROBP": 0.5, "AIF1": 0.5, "SERPINA1": 1,
             "MS4A6A": 1, "CD36": 1, "CEBPD": 1, "LST1": 0.5, "KCTD12": 1,
             "CPVL": 1, "NCF2": 1, "TYMP": 0.5},
    "NK": {"NKG7": 2, "GNLY": 2, "KLRD1": 2, "KLRF1": 2, "PRF1": 1.5, "GZMB": 1.5,
           "GZMA": 1, "GZMH": 0.5, "FGFBP2": 1, "SPON2": 1.5, "CST7": 1, "CTSW": 1,
           "KLRC1": 0.5, "NCAM1": 1, "FCGR3A": 1, "SH2D1B": 1, "CD160": 0.5,
           "IL2RB": 1, "TXK": 0.5, "XCL2": 0.5, "TYROBP": 1, "FCER1G": 1},
    "T": {"CD3E": 2, "CD3D": 2, "CD3G": 1.5, "TRAC": 1.5, "TRBC1": 1, "TRBC2": 1.5,
          "CD5": 1, "CD6": 1, "CD28": 1, "BCL11B": 1, "TRAT1": 1, "LAT": 0.5,
          "CD2": 0.5, "LCK": 0.5, "IL7R": 1, "CD27": 0.5, "TCF7": 1, "LEF1": 0.5},
    # T-cell co-receptor
    "CD4": {"CD4": 2, "CD40LG": 2, "ANKRD55": 0.5},
    "CD8": {"CD8A": 2, "CD8B": 2, "CD8B2": 1},
    # differentiation state
    "NAIVE": {"CCR7": 1.5, "SELL": 1, "LEF1": 1, "LRRN3": 1.5, "NOSIP": 1,
              "PECAM1": 0.5, "SOX4": 0.5, "ACTN1": 1, "TSHZ2": 1, "FHIT": 1,
              "MAL": 1, "BACH2": 1, "SATB1": 0.5, "PRKCA": 0.5},
    "MEM": {"S100A4": 1.5, "S100A11": 1, "ANXA1": 1.5, "LGALS1": 1, "LGALS3": 0.5,
            "AHNAK": 1, "KLRB1": 1.5, "IL32": 1, "TIMP1": 1, "ITGB1": 1,
            "PLP2": 0.5, "CD58": 0.5, "LMNA": 0.5, "VIM": 0.5, "ANXA2": 1,
            "SH3BGRL3": 0.5, "PRDM1": 0.5, "MAF": 0.5, "CCR6": 0.5, "CXCR3": 0.5,
            "HOPX": 0.5, "GZMK": 0.5, "CCL5": 0.5, "FAS": 0.5, "MYADM": 0.5,
            "TNFRSF4": 0.5, "GPR183": 0.5},
    "TREG": {"FOXP3": 3, "IL2RA": 2.5, "CTLA4": 2, "RTKN2": 2, "IKZF2": 1.5,
             "TIGIT": 1, "FANK1": 1, "LAYN": 0.5, "TNFRSF18": 1, "HACD1": 0.5,
             "F5": 1, "DUSP4": 0.5, "CCR4": 0.5, "BATF": 0.5, "TNFRSF4": 0.5},
    "IL7R": {"IL7R": 1},
    "CD8B": {"CD8B": 1, "CD8B2": 0.5},
}

GROUP_NAMES = list(GROUPS)

# Per-class linear weights on group scores (columns follow GROUP_NAMES order
# via dict lookup).
LIN = {
    "B_cell":        {"B": 4.0, "T": -1.0, "MONO": -1.0, "NK": -1.0},
    "CD14_monocyte": {"MONO": 4.0, "B": -1.0, "T": -1.0, "NK": -0.5},
    "NK_cell":       {"NK": 4.0, "T": -3.0, "B": -1.0, "MONO": -1.0, "CD8B": -1.0},
    "CD4_memory_T":  {"T": 4.0, "NK": -1.5, "B": -1.5, "MONO": -1.5},
    # protein CD45RA+ CD8 includes cytotoxic TEMRA-like cells -> lighter NK penalty
    "CD8_naive_T":   {"T": 4.0, "NK": -0.5, "B": -1.5, "MONO": -1.5},
    "CD4_naive_T":   {"T": 4.0, "NK": -1.5, "B": -1.5, "MONO": -1.5},
    "Treg":          {"T": 4.0, "NK": -1.5, "B": -1.5, "MONO": -1.5},
}

BIAS = {"B_cell": 0.0, "CD14_monocyte": 0.0, "NK_cell": 0.0, "CD4_memory_T": 0.3,
        "CD8_naive_T": -0.7, "CD4_naive_T": 0.0, "Treg": -0.3}

# Gate = "looks like a T cell" (group-average scores).  Positive (~2-4) in T
# cells, strongly negative in B / monocytes / NK.
GATE = {"T": 6.0, "NK": -3.0, "B": -6.0, "MONO": -6.0}
GATE_BIAS = -1.8

# T-subset evidence units.  Evidence e = sum_g w_g * x_g + const, with w_g in
# logit units per unit of log-expression (raw, not averaged).  Hidden unit is
# relu(SCALE*e + gate); output weights are out/SCALE, and a compensating
# relu(gate) unit removes the gate baseline, so in T cells the net logit
# contribution is out[c] * e.
SCALE = 0.4
HIDDEN = [
    # CD8 (+) versus CD4 (-) co-receptor lineage
    ("cd8",
     {"CD8A": 1.0, "CD8B": 1.2, "CD8B2": 0.4, "NELL2": 0.3, "LINC02446": 0.3,
      "CD248": 0.2, "S100B": 0.3, "GZMH": 0.5, "NKG7": 0.3, "FGFBP2": 0.3,
      "CD4": -1.0, "CD40LG": -0.8, "ANKRD55": -0.2},
     {"CD8_naive_T": 1.0, "CD4_memory_T": -0.5, "CD4_naive_T": -0.5, "Treg": -0.5}),
    # memory/effector (+) versus naive (-)
    ("nm",
     {"S100A4": 0.5, "ANXA1": 0.4, "KLRB1": 0.5, "IL32": 0.2, "AHNAK": 0.3,
      "ITGB1": 0.4, "TIMP1": 0.3, "LGALS1": 0.3, "S100A11": 0.3, "ANXA2": 0.4,
      "CCR6": 0.4, "MAF": 0.3, "PRDM1": 0.3, "HOPX": 0.3, "CD58": 0.3, "LMNA": 0.3,
      "IL7R": 0.15, "TNFRSF4": 0.3, "CXCR3": 0.3, "CCR4": 0.3, "FAS": 0.3,
      "GZMK": 0.3, "CCL5": 0.3, "PLP2": 0.2, "MYADM": 0.2, "SH3BGRL3": 0.2,
      "EMP3": 0.2, "VIM": 0.2, "CD99": 0.1, "AQP3": 0.3, "PIK3IP1": -0.2,
      "RORA": 0.2, "LGALS3": 0.2, "CXCR6": 0.3,
      "CCR7": -0.4, "SELL": -0.3, "LEF1": -0.3, "LRRN3": -0.5, "NOSIP": -0.4,
      "PECAM1": -0.3, "SOX4": -0.3, "ACTN1": -0.4, "TSHZ2": -0.5, "FHIT": -0.4,
      "MAL": -0.3, "BACH2": -0.3, "SATB1": -0.2, "PRKCA": -0.2, "NUCB2": -0.3,
      "CHI3L2": -0.3, "TCF7": -0.1, "const": -0.7},
     # protein-CD45RA+ CD8 includes effector-memory-RA cells: weak penalty only
     {"CD4_memory_T": 0.6, "Treg": 0.2, "CD4_naive_T": -0.5, "CD8_naive_T": 0.0}),
    # regulatory T programme (+) versus conventional
    ("treg",
     {"FOXP3": 2.5, "IL2RA": 1.5, "CTLA4": 1.2, "RTKN2": 1.5, "IKZF2": 1.0,
      "FANK1": 0.8, "TNFRSF18": 0.5, "F5": 0.5, "HACD1": 0.4, "LAYN": 0.4,
      "TIGIT": 0.5, "FCRL3": 0.8, "LAIR2": 0.6, "AC133644.2": 0.6,
      "IL7R": -0.8, "KLRB1": -0.3, "CD40LG": -0.3},
     {"Treg": 1.0, "CD4_memory_T": -0.3, "CD4_naive_T": -0.3, "CD8_naive_T": -0.3}),
]


def group_vectors(features):
    idx = {g: i for i, g in enumerate(features)}
    n = len(features)
    vecs = {}
    missing = []
    for name, genes in GROUPS.items():
        v = np.zeros(n)
        tot = 0.0
        for g, w in genes.items():
            if g in idx:
                v[idx[g]] += w
                tot += w
            else:
                missing.append((name, g))
        if tot > 0:
            v /= tot
        vecs[name] = v
    return vecs, missing


def build(features, classes):
    vecs, _ = group_vectors(features)
    n = len(features)
    C = len(classes)
    ci = {c: i for i, c in enumerate(classes)}

    W0 = np.zeros((C, n))
    b = np.zeros(C)
    for c, d in LIN.items():
        for k, w in d.items():
            W0[ci[c]] += w * vecs[k]
        b[ci[c]] = BIAS[c]

    # Units 0..H-1: relu(evidence_h + gate); unit H: relu(gate) with output
    # weights that cancel the gate baseline, so inside clear T cells the net
    # contribution is sum_h out_h * evidence_h, and outside T cells it is ~0.
    H = len(HIDDEN)
    W1 = np.zeros((H + 1, n))
    b1 = np.zeros(H + 1)
    W2 = np.zeros((C, H + 1))
    gate = np.zeros(n)
    for k, w in GATE.items():
        gate += w * vecs[k]
    idx = {g: i for i, g in enumerate(features)}
    for h, (name, ev, out) in enumerate(HIDDEN):
        const = 0.0
        for g, w in ev.items():
            if g == "const":
                const = w
            elif g in idx:
                W1[h, idx[g]] += SCALE * w
        W1[h] += gate
        b1[h] = GATE_BIAS + SCALE * const
        for c, w in out.items():
            W2[ci[c], h] = w / SCALE
            W2[ci[c], H] -= w / SCALE
    W1[H] = gate
    b1[H] = GATE_BIAS

    return {"W0": W0.astype(np.float64), "b": b, "W1": W1, "b1": b1, "W2": W2}
