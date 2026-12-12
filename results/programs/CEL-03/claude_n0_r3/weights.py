"""Hand-written marker-gene classifier for 7 protein-defined PBMC types.

Linear model only (no hidden layer). Every class logit is a sum of hand-weighted
gene modules (marker sets with weights set from immunology knowledge):

    B_cell        = B
    CD14_monocyte = MONO
    NK_cell       = NK + CYTO
    CD8_naive_T   = T + CD8 + NAIVE + 0.3*MEM + 0.7*CYTO + b8
    CD4_naive_T   = T + CD4 + NAIVE
    CD4_memory_T  = T + CD4 + MEM + bM
    Treg          = T + CD4 + 0.5*NAIVE + 0.5*MEM + TREG - 0.4*IL7R + bT

The input x is ln(1 + 1e4 * count / total), so one detected UMI is ~1.1 and
highly expressed genes are 3-6. Weights were chosen so lineage modules
(T ~ 10, B ~ 20, MONO ~ 30, NK+CYTO ~ 16 in their own cells) dominate the
smaller subtype modules (naive/memory/CD8/Treg ~ 2-8).

Note: the "CD8_naive_T" class is defined by protein as CD8+ CD45RA+ CD45RO-,
which also contains CD8 TEMRA (cytotoxic) cells; there is no CD8 memory class,
so the CD8 logit accepts both naive and cytotoxic CD8 programs.
"""
import numpy as np

# --- lineage modules -------------------------------------------------------
MONO = {
    "LYZ": 0.5, "S100A8": 0.5, "S100A9": 0.5, "CST3": 0.4, "CD14": 1.0,
    "FCN1": 1.0, "VCAN": 1.0, "S100A12": 0.7, "MNDA": 0.7, "CSF3R": 0.7,
    "CTSS": 0.4, "LST1": 0.3, "AIF1": 0.3, "SERPINA1": 0.6, "MS4A6A": 0.7,
    "CD36": 0.7, "LGALS2": 0.4, "CPVL": 0.5, "CYBB": 0.4, "CLEC12A": 0.5,
    "CLEC7A": 0.4, "G0S2": 0.3, "IL1B": 0.2, "TYROBP": 0.3, "FCER1G": 0.3,
    "FGL2": 0.2, "CD68": 0.3,
}

B = {
    "MS4A1": 1.0, "CD79A": 1.0, "CD79B": 0.7, "CD19": 1.0, "BANK1": 1.0,
    "CD22": 0.8, "PAX5": 1.0, "IGHM": 0.4, "IGHD": 0.6, "TCL1A": 0.5,
    "VPREB3": 0.6, "FCRL1": 0.8, "FCRLA": 0.8, "BLK": 0.8, "CD72": 0.6,
    "SPIB": 0.4, "TNFRSF13C": 0.8, "IGKC": 0.2, "IGLC2": 0.1, "CD74": 0.1,
    "HLA-DRA": 0.2,
}

# NK-specific (relative to cytotoxic CD8 T cells)
NK = {
    "KLRF1": 1.2, "SH2D1B": 1.0, "NCAM1": 0.8, "MYOM2": 0.6, "FCER1G": 0.8,
    "TYROBP": 0.6, "TRDC": 0.5, "NCR1": 0.8, "SPON2": 0.4, "IL2RB": 0.3,
    "XCL1": 0.3, "XCL2": 0.3, "KLRC1": 0.4,
}

# cytotoxic program shared by NK and CD8 TEMRA
CYTO = {
    "GNLY": 0.3, "NKG7": 0.3, "GZMB": 0.4, "PRF1": 0.4, "FGFBP2": 0.4,
    "KLRD1": 0.4, "CST7": 0.3, "GZMA": 0.3, "GZMH": 0.4, "CTSW": 0.3,
    "CCL4": 0.2, "CCL5": 0.2, "CX3CR1": 0.3, "ADGRG1": 0.3,
}

# T-cell lineage (low in NK cells)
T = {
    "CD3D": 0.8, "CD3E": 0.8, "CD3G": 0.8, "TRAC": 0.8, "TRBC1": 0.4,
    "TRBC2": 0.4, "BCL11B": 0.8, "CD5": 0.6, "CD6": 0.6, "TRAT1": 0.6,
    "CD28": 0.4, "LCK": 0.3, "CD2": 0.2, "THEMIS": 0.5, "CD247": 0.1,
}

# --- T-subtype modules -----------------------------------------------------
CD8 = {
    "CD8A": 1.5, "CD8B": 1.8, "CD8B2": 0.5, "KLRK1": 0.6, "LINC02446": 1.0,
    "CD248": 0.8, "S100B": 0.8, "NELL2": 0.5, "CRTAM": 0.5, "OXNAD1": 0.2,
}

CD4 = {
    "CD4": 1.2, "CD40LG": 1.0, "ANKRD55": 0.5, "ADTRP": 0.3,
}

NAIVE = {
    "CCR7": 0.5, "SELL": 0.4, "LEF1": 0.5, "TCF7": 0.2, "NOSIP": 0.4,
    "LRRN3": 0.5, "FHIT": 0.5, "PECAM1": 0.3, "TSHZ2": 0.4, "SOX4": 0.3,
    "PIK3IP1": 0.3, "MAL": 0.3, "BACH2": 0.3, "CR2": 0.2, "ACTN1": 0.3,
    "SATB1": 0.3, "CHI3L2": 0.3, "TRABD2A": 0.3, "NUCB2": 0.3, "LDHB": 0.1,
}

MEM = {
    "S100A4": 0.6, "ANXA1": 0.5, "IL32": 0.4, "KLRB1": 0.5, "GZMK": 0.4,
    "CCL5": 0.3, "ITGB1": 0.5, "AQP3": 0.3, "CRIP1": 0.3, "TIMP1": 0.4,
    "VIM": 0.2, "S100A11": 0.3, "AHNAK": 0.3, "LMNA": 0.3, "PLP2": 0.3,
    "CCR6": 0.4, "CCR4": 0.3, "CXCR3": 0.3, "MAF": 0.3, "HOPX": 0.3,
    "PRDM1": 0.3, "LGALS1": 0.3, "DUSP4": 0.2, "CD58": 0.3, "TNFRSF4": 0.2,
    "LYAR": 0.2,
}

TREG = {
    "FOXP3": 2.5, "RTKN2": 1.0, "IL2RA": 1.0, "CTLA4": 0.8, "IKZF2": 0.8,
    "TIGIT": 0.5, "FCRL3": 0.6, "LAIR2": 0.6, "AC133644.2": 0.6,
    "IKZF4": 0.5, "TNFRSF18": 0.4, "IL7R": -0.4,
}

# class recipe: list of (module, multiplier); plus bias
RECIPE = {
    "B_cell": [(B, 1.0)],
    "CD14_monocyte": [(MONO, 1.0)],
    "NK_cell": [(NK, 1.0), (CYTO, 1.0)],
    "CD8_naive_T": [(T, 1.0), (CD8, 1.0), (NAIVE, 1.0), (MEM, 0.3), (CYTO, 0.7)],
    "CD4_naive_T": [(T, 1.0), (CD4, 1.0), (NAIVE, 1.0)],
    "CD4_memory_T": [(T, 1.0), (CD4, 1.0), (MEM, 1.0)],
    "Treg": [(T, 1.0), (CD4, 1.0), (NAIVE, 0.5), (MEM, 0.5), (TREG, 1.0)],
}

BIAS = {
    "B_cell": 0.0,
    "CD14_monocyte": 0.0,
    "NK_cell": 0.0,
    "CD8_naive_T": -1.4,
    "CD4_naive_T": 0.0,
    "CD4_memory_T": -1.5,
    "Treg": -2.4,
}


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    for ci, cname in enumerate(classes):
        for module, mult in RECIPE[cname]:
            for gene, w in module.items():
                if gene in idx:
                    W0[ci, idx[gene]] += mult * w
        b[ci] = BIAS[cname]
    return {"W0": W0, "b": b}
