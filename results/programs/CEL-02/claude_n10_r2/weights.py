"""Hand-written marker-gene classifier for 7 CITE-seq-defined PBMC types.

logits = W0 @ x + b  (linear model; no hidden layer)

Each class logit is a weighted sum of log-normalised expression of marker genes taken from
immunology knowledge (lineage markers shared by related classes + subtype markers), plus a
hand-set bias.  Nothing is fitted.
"""
import re

import numpy as np

RP_W = 0.02
RP_BASE = 2.45

CLASSES = ["B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T",
           "CD8_naive_T", "CD4_naive_T", "Treg"]

# ---------------------------------------------------------------- lineage modules
T_CORE = {  # all T-cell classes
    "CD3E": 1.0, "CD3D": 1.0, "CD3G": 0.8, "TRAC": 0.8, "TRBC1": 0.4, "TRBC2": 0.5,
    "CD5": 0.6, "CD6": 0.6, "CD28": 0.6, "BCL11B": 0.6, "TRAT1": 0.6, "LEF1": 0.3,
    "TCF7": 0.4, "CD27": 0.3, "LDHB": 0.2, "IL7R": 0.3, "CD2": 0.3, "LCK": 0.2,
    "THEMIS": 0.4,
}
# genes that argue against T (used negatively on T classes)
T_NEG = {
    "NKG7": 0.6, "GNLY": 0.6, "GZMB": 0.5, "PRF1": 0.4, "KLRF1": 0.5, "KLRD1": 0.4,
    "FGFBP2": 0.4, "SPON2": 0.4, "TYROBP": 0.5, "FCER1G": 0.5,
    "LYZ": 0.3, "S100A8": 0.3, "S100A9": 0.3, "CST3": 0.4,
    "MS4A1": 0.5, "CD79A": 0.5, "CD79B": 0.4, "HLA-DRA": 0.3, "CD74": 0.15,
}

B_MARK = {
    "MS4A1": 1.5, "CD79A": 1.5, "CD79B": 1.0, "CD19": 1.0, "BANK1": 1.0, "CD22": 0.8,
    "IGHM": 0.7, "IGHD": 0.8, "TCL1A": 0.6, "VPREB3": 0.6, "FCRLA": 0.6, "PAX5": 0.8,
    "BLK": 0.6, "FCER2": 0.5, "HLA-DQA1": 0.3, "HLA-DRA": 0.3, "CD74": 0.2,
    "IGKC": 0.2, "FCRL1": 0.5, "FCRL5": 0.3, "LINC00926": 0.5, "SPIB": 0.3,
    "CD3E": -0.8, "CD3D": -0.8, "LYZ": -0.4, "S100A9": -0.3, "NKG7": -0.5, "GNLY": -0.4,
}

MONO_MARK = {
    "CD14": 1.2, "LYZ": 0.6, "S100A8": 0.6, "S100A9": 0.6, "S100A12": 0.6, "FCN1": 1.0,
    "VCAN": 1.0, "CST3": 0.6, "CSF3R": 0.7, "MNDA": 0.8, "CTSS": 0.5, "LGALS2": 0.5,
    "CD68": 0.5, "FCER1G": 0.3, "TYROBP": 0.3, "SERPINA1": 0.6, "AIF1": 0.4,
    "CEBPD": 0.4, "G0S2": 0.3, "IL1B": 0.2, "MS4A6A": 0.6, "CD36": 0.6, "LST1": 0.3,
    "FGL2": 0.3, "TYMP": 0.4, "PSAP": 0.2, "NCF2": 0.4, "CPVL": 0.4,
    "CD3E": -0.8, "CD3D": -0.8, "MS4A1": -0.6, "CD79A": -0.6, "NKG7": -0.4, "GNLY": -0.4,
    "FCGR3A": -0.3, "PRF1": -0.4, "KLRD1": -0.4, "GZMB": -0.3, "KLRF1": -0.4, "GZMA": -0.2,
}

NK_MARK = {
    "NKG7": 0.8, "GNLY": 0.8, "KLRD1": 0.8, "KLRF1": 1.2, "PRF1": 0.8, "GZMB": 0.7,
    "GZMA": 0.4, "FGFBP2": 0.7, "SPON2": 0.7, "CTSW": 0.4, "CST7": 0.4, "SH2D1B": 0.8,
    "TYROBP": 0.6, "FCER1G": 0.5, "NCAM1": 0.8, "FCGR3A": 0.5, "TRDC": 0.4, "IL2RB": 0.4,
    "HOPX": 0.3, "KLRC1": 0.4, "CLIC3": 0.4, "PTGDR": 0.3, "AKR1C3": 0.3, "CD160": 0.3,
    "CD3E": -1.0, "CD3D": -1.0, "CD3G": -0.8, "TRAC": -0.6, "CD5": -0.6, "CD6": -0.5,
    "CD28": -0.5, "LYZ": -0.3, "S100A9": -0.3, "CST3": -0.3, "MS4A1": -0.5, "CD79A": -0.5,
    "CD8B": -0.8, "CD4": -0.3, "IL7R": -0.3, "LEF1": -0.5, "CCR7": -0.4, "CD27": -0.3,
    "S100A8": -0.3, "CD14": -0.4, "FCN1": -0.3,
}

# ---------------------------------------------------------------- T subtype modules
CD4_MARK = {"CD4": 0.9, "CD40LG": 0.7, "ANKRD55": 0.3, "ZBTB7B": 0.3,
            "CD8A": -1.2, "CD8B": -1.2}
CD8_MARK = {"CD8A": 1.4, "CD8B": 1.4, "CD4": -0.9, "CD40LG": -0.6,
            "LINC02446": 0.6, "S100B": 0.5, "CRTAM": 0.2, "CD248": 0.3,
            "RUNX3": 0.2, "OXNAD1": 0.2}

NAIVE = {"CCR7": 0.5, "SELL": 0.4, "LEF1": 0.4, "TCF7": 0.2, "NOSIP": 0.4, "PIK3IP1": 0.3,
         "LRRN3": 0.5, "FHIT": 0.4, "SATB1": 0.3, "BACH2": 0.4, "PRKCA": 0.3,
         "ACTN1": 0.3, "TSHZ2": 0.3, "PECAM1": 0.3, "SOX4": 0.3, "CR2": 0.3,
         "MYC": 0.2, "NUCB2": 0.2, "RGS10": 0.2, "AIF1": 0.0}
MEMORY = {"S100A4": 0.5, "ANXA1": 0.4, "IL32": 0.3, "ITGB1": 0.5, "AQP3": 0.4,
          "KLRB1": 0.5, "LGALS1": 0.3, "TIMP1": 0.3, "CRIP1": 0.3, "VIM": 0.2,
          "S100A11": 0.3, "GPR183": 0.1, "CCL5": 0.4, "GZMK": 0.4, "AHNAK": 0.2,
          "ANXA2": 0.3, "LMNA": 0.2, "MYO1F": 0.2, "SH3BGRL3": 0.1, "PTGER2": 0.2,
          "TNFRSF4": 0.1, "HOPX": 0.2, "MAF": 0.3, "CD58": 0.2, "PLP2": 0.2,
          "CCR6": 0.3, "RORC": 0.2, "CXCR3": 0.2, "CCR4": 0.2, "IL7R": 0.2,
          "FAS": 0.4, "PRDM1": 0.3, "GATA3": 0.2, "TBX21": 0.2, "EMP3": 0.2,
          "IL2RB": 0.2, "LGALS3": 0.3, "CD44": 0.2}
TREG = {"FOXP3": 2.6, "RTKN2": 1.8, "IL2RA": 1.5, "CTLA4": 1.2, "IKZF2": 1.2,
        "TIGIT": 0.6, "LAIR2": 0.8, "FCRL3": 0.6, "LRRC32": 0.6, "F5": 0.5,
        "HACD1": 0.4, "DUSP4": 0.4, "CCR4": 0.3, "TNFRSF18": 0.4, "TNFRSF4": 0.2,
        "ICOS": 0.2, "AC133644.2": 0.6, "BATF": 0.2, "CCR8": 0.4, "IL7R": -1.2, "MAGEH1": 0.6, "ENTPD1": 0.4, "TNFRSF1B": 0.3,
        "IL1R2": 0.3, "PHTF2": 0.2,
        "PTGER2": 0.0}


def _add(W, idx, k, d, scale=1.0):
    for g, w in d.items():
        i = idx.get(g)
        if i is not None:
            W[k, i] += scale * w


def build(features, classes):
    idx = {}
    for i, g in enumerate(features):
        idx.setdefault(g, i)
    K = {c: j for j, c in enumerate(classes)}
    W = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)

    _add(W, idx, K["B_cell"], B_MARK)
    _add(W, idx, K["CD14_monocyte"], MONO_MARK)
    _add(W, idx, K["NK_cell"], NK_MARK)

    tcls = ["CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg"]
    for c in tcls:
        _add(W, idx, K[c], T_CORE)
        _add(W, idx, K[c], T_NEG, -1.0)

    for c in ["CD4_memory_T", "CD4_naive_T", "Treg"]:
        _add(W, idx, K[c], CD4_MARK)
    _add(W, idx, K["CD8_naive_T"], CD8_MARK)

    _add(W, idx, K["CD4_naive_T"], NAIVE)
    _add(W, idx, K["CD8_naive_T"], NAIVE)
    _add(W, idx, K["CD4_memory_T"], MEMORY)
    # Tregs are mostly CD45RO+ (memory-like) but lack Th1/Th17 effector genes and CD127
    effector = {"CCL5", "GZMK", "KLRB1", "CCR6", "RORC", "CXCR3", "TBX21", "IL7R", "PRDM1",
                "HOPX", "MAF", "IL2RB"}
    _add(W, idx, K["Treg"], {g: w for g, w in MEMORY.items() if g not in effector}, 0.9)
    _add(W, idx, K["Treg"], NAIVE, 0.3)
    _add(W, idx, K["Treg"], TREG)
    # memory cells are not Treg: penalise Treg genes a bit on memory class
    _add(W, idx, K["CD4_memory_T"], {"FOXP3": -0.8, "RTKN2": -0.5, "IL2RA": -0.3})

    # naive T cells carry a higher ribosomal-protein transcript load than memory T cells.
    # Small weight on every cytosolic RP gene, offset by the expected baseline sum
    # (~RP_BASE per gene in a T cell) so only the excess counts.
    rp = [i for i, g in enumerate(features) if re.fullmatch(r"RP[LS]\d+[AX]?", g)]
    for c in ["CD4_naive_T", "CD8_naive_T"]:
        W[K[c], rp] += RP_W
        b[K[c]] -= RP_W * RP_BASE * len(rp)

    # biases: priors / thresholds (Treg needs real evidence)
    b[K["Treg"]] = -1.2
    b[K["CD8_naive_T"]] += -1.1
    b[K["B_cell"]] = -1.0
    b[K["NK_cell"]] = -1.0
    b[K["CD14_monocyte"]] = -1.0
    return {"W0": W, "b": b}
