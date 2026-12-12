"""Hand-written marker-gene classifier for 8 purified PBMC populations (Zheng et al. 2017).

Every weight below is a constant chosen from prior immunology knowledge; nothing is fitted.
Logit of a class = sum over marker genes of (weight * log-normalised expression) + bias.

Structure
- Lineage blocks (B, monocyte, CD34+ progenitor, NK) are positive marker sets with a few
  negative "wrong-lineage" genes.
- The four T-cell classes share a pan-T block, and are separated by
  * a CD4-vs-CD8 axis (CD8A/CD8B vs CD4/CD40LG),
  * a naive-vs-memory axis (CCR7/LEF1/SELL/TCF7... vs S100A4/ANXA1/IL32/KLRB1...),
  * a Treg block (FOXP3, IL2RA, CTLA4, IKZF2, TIGIT, RTKN2 ...) and low IL7R (CD127-low Tregs).
"""
import numpy as np

# Gene aliases: hg19 (Ensembl 75-era) symbols that may differ from current symbols.
ALIASES = {
    "SMIM24": ["C19orf77"],
    "FAM30A": ["KIAA0125"],
    "PRSS57": ["AC005379.1"],
    "TRAC": ["TRAC"],
    "LINC00926": ["RP11-472N13.3"],
    "HACD1": ["PTPLA"],
    "CYTIP": ["PSCDBP"],
}

# ---------------------------------------------------------------- lineage blocks
B_CELL = {
    "CD79A": 1.2, "CD79B": 0.9, "MS4A1": 1.2, "CD19": 1.0, "CD22": 0.8, "BANK1": 0.9,
    "CD74": 0.25, "HLA-DRA": 0.25, "HLA-DQA1": 0.3, "HLA-DQB1": 0.3, "HLA-DRB1": 0.15,
    "HLA-DPB1": 0.15, "HLA-DPA1": 0.15,
    "IGHM": 0.6, "IGHD": 0.8, "IGKC": 0.4, "IGLC2": 0.3, "IGLC3": 0.2,
    "TCL1A": 0.8, "VPREB3": 0.8, "FCER2": 0.8, "BLK": 0.8, "FCRLA": 0.8, "LINC00926": 0.8,
    "HVCN1": 0.5, "SPIB": 0.6, "PAX5": 0.9, "TNFRSF13C": 0.7, "CD72": 0.6, "MEF2C": 0.4,
    "FCRL1": 0.6, "FCRL2": 0.4, "CD24": 0.4, "POU2AF1": 0.6, "BLNK": 0.6, "EBF1": 0.8,
    "CR2": 0.6, "IRF8": 0.2, "CD40": 0.4, "FCRL5": 0.3, "TNFRSF13B": 0.4, "CD27": -0.1,
    # wrong lineage
    "CD34": -1.0, "SOX4": -0.3, "CD3D": -0.6, "CD3E": -0.4, "LYZ": -0.3, "S100A8": -0.3,
    "NKG7": -0.4, "GNLY": -0.3,
}

MONO = {
    "LYZ": 0.8, "S100A8": 0.8, "S100A9": 0.8, "S100A12": 0.6, "CD14": 1.0, "FCN1": 0.8,
    "VCAN": 0.8, "CST3": 0.5, "TYROBP": 0.4, "FCER1G": 0.4, "LGALS2": 0.6, "CSTA": 0.6,
    "MNDA": 0.7, "CD68": 0.5, "CTSS": 0.5, "SERPINA1": 0.6, "LST1": 0.4, "AIF1": 0.4,
    "CFD": 0.5, "MS4A6A": 0.6, "CEBPD": 0.4, "TYMP": 0.4, "FPR1": 0.6, "CD36": 0.6,
    "CSF3R": 0.5, "LGALS3": 0.3, "FTL": 0.2, "PSAP": 0.3, "NCF2": 0.5, "CEBPB": 0.4,
    "MAFB": 0.5, "CLEC7A": 0.5, "KLF4": 0.4, "LILRB2": 0.5, "CPVL": 0.5, "MS4A7": 0.3,
    "CD163": 0.4, "FCGR1A": 0.4, "CLEC12A": 0.4, "TLR2": 0.4, "ITGAM": 0.4, "SPI1": 0.4,
    "RNF130": 0.3, "CYBB": 0.4, "MPEG1": 0.4, "TNFAIP2": 0.3, "IFI30": 0.3,
    # wrong lineage
    "CD34": -1.0, "CD3D": -0.6, "CD3E": -0.4, "CD79A": -0.5, "MS4A1": -0.5, "NKG7": -0.3,
    "GNLY": -0.3, "IL7R": -0.3,
}

CD34P = {
    "CD34": 1.5, "SPINK2": 1.2, "PRSS57": 1.0, "CRHBP": 1.0, "SOX4": 0.5, "HOPX": 0.3,
    "MEIS1": 0.8, "CD164": 0.4, "STMN1": 0.4, "EGFL7": 0.7, "AVP": 1.0, "GATA2": 0.8,
    "MYB": 0.6, "KIT": 0.8, "FLT3": 0.6, "PROM1": 0.8, "MLLT3": 0.5, "HLF": 0.8,
    "CYTL1": 1.0, "SMIM24": 0.8, "IGLL1": 0.6, "DNTT": 0.6, "MPO": 0.5, "ELANE": 0.4,
    "AZU1": 0.4, "PRTN3": 0.4, "CTSG": 0.4, "GATA1": 0.6, "KLF1": 0.5, "TFRC": 0.3,
    "CPA3": 0.6, "NPM1": 0.15, "MDK": 0.4, "FAM30A": 0.6, "BAALC": 0.8, "ERG": 0.6,
    "LAPTM4B": 0.6, "CDK6": 0.5, "NPR3": 0.5, "MSI2": 0.3, "HMGA1": 0.3, "TUBB": 0.2,
    "SPN": 0.0, "ANGPT1": 0.6, "MECOM": 0.6, "PDZD8": 0.0, "C1QTNF4": 0.5, "PBX1": 0.4,
    "VPREB1": 0.5, "MZB1": 0.0, "HBD": 0.3, "CA1": 0.3, "PLEK": 0.0, "PF4": 0.0,
    "TPSAB1": 0.4, "HPGDS": 0.3, "SERPINB1": 0.2, "IMPDH2": 0.2, "NME1": 0.2,
    # wrong lineage
    "CD3D": -0.6, "CD3E": -0.4, "S100A8": -0.3, "S100A9": -0.3, "CD14": -0.4, "FCN1": -0.3,
    "MS4A1": -0.5, "NKG7": -0.3, "GNLY": -0.3, "IL7R": -0.3,
}

NK = {
    "GNLY": 0.8, "NKG7": 0.8, "GZMB": 0.6, "PRF1": 0.6, "KLRD1": 0.8, "KLRF1": 1.2,
    "FCGR3A": 0.6, "CST7": 0.4, "GZMA": 0.4, "CTSW": 0.4, "FGFBP2": 0.6, "SPON2": 0.8,
    "XCL2": 0.6, "XCL1": 0.5, "KLRC1": 0.6, "NCAM1": 1.0, "SH2D1B": 1.2, "TYROBP": 0.8,
    "FCER1G": 0.8, "CD160": 0.6, "PRSS23": 0.4, "CLIC3": 0.6, "AKR1C3": 0.6, "IL2RB": 0.5,
    "CCL4": 0.3, "CCL3": 0.2, "MATK": 0.5, "HOPX": 0.3, "TXK": 0.2, "IGFBP7": 0.4,
    "KIR2DL1": 0.6, "KIR2DL3": 0.6, "KIR2DL4": 0.6, "KIR3DL1": 0.6, "KIR3DL2": 0.5,
    "KLRC2": 0.4, "KLRC3": 0.3, "GZMH": 0.3, "CD247": 0.2, "KLRB1": 0.1, "CMC1": 0.3,
    "SYNE1": 0.0, "SAMD3": 0.2, "TTC38": 0.3, "LAIR2": 0.0, "B3GNT7": 0.3, "PTGDR": 0.4,
    "ADGRG1": 0.3, "GPR56": 0.3, "LINC00996": 0.0, "SH2D2A": 0.0, "TBX21": 0.4,
    "EOMES": 0.2, "ID2": 0.2, "RAMP1": 0.0, "CEBPD": 0.0,
    # wrong lineage: T-cell genes absent from NK cells
    "CD3D": -1.0, "CD3G": -0.8, "CD3E": -0.6, "CD5": -0.8, "CD6": -0.6, "CD28": -0.8,
    "BCL11B": -0.5, "TRAT1": -0.6, "CD8B": -1.0, "IL7R": -0.4, "CD4": -0.3, "CD40LG": -0.4,
    "LEF1": -0.3, "CCR7": -0.3, "TRAC": -0.6, "TRBC1": -0.3, "TRBC2": -0.3, "MAL": -0.3,
    "LYZ": -0.4, "S100A8": -0.4, "CD79A": -0.5, "MS4A1": -0.5, "CD34": -0.8,
}

# ---------------------------------------------------------------- T-cell blocks
T_COMMON = {
    "CD3D": 1.0, "CD3E": 1.0, "CD3G": 0.8, "TRAC": 0.6, "TRBC1": 0.4, "TRBC2": 0.4,
    "CD2": 0.3, "CD5": 0.6, "CD6": 0.6, "CD28": 0.6, "LCK": 0.3, "IL7R": 0.4, "LDHB": 0.3,
    "CD27": 0.3, "TRAT1": 0.6, "BCL11B": 0.6, "CD247": 0.2, "SPOCK2": 0.2, "LAT": 0.3,
    "ITK": 0.3, "GIMAP7": 0.1, "TCF7": 0.2, "CD96": 0.1, "UBASH3A": 0.3, "THEMIS": 0.4,
    # wrong lineage
    "LYZ": -0.4, "S100A8": -0.4, "S100A9": -0.3, "CD79A": -0.6, "MS4A1": -0.6, "CD74": -0.2,
    "HLA-DRA": -0.2, "CD34": -0.8, "GNLY": -0.3, "TYROBP": -0.4, "FCER1G": -0.4,
    "KLRF1": -0.5, "SH2D1B": -0.5,
}

CD4_AXIS = {"CD4": 0.8, "CD40LG": 0.6, "ANKRD55": 0.3, "MAL": 0.15, "TSHZ2": 0.15,
            "CD8A": -1.2, "CD8B": -1.5, "TARP": -0.3}
CD8_AXIS = {"CD8A": 1.5, "CD8B": 1.8, "NELL2": 0.5, "CD248": 0.4, "S100B": 0.4, "TARP": 0.4,
            "KLRK1": 0.2, "CD4": -0.8, "CD40LG": -0.6, "FOXP3": -1.0, "IL2RA": -0.4,
            "ANKRD55": -0.3}

NAIVE = {
    "CCR7": 0.5, "SELL": 0.4, "LEF1": 0.6, "TCF7": 0.3, "NOSIP": 0.3, "PIK3IP1": 0.3,
    "LRRN3": 0.5, "FHIT": 0.4, "TSHZ2": 0.3, "RCAN3": 0.3, "ACTN1": 0.3, "BACH2": 0.3,
    "PECAM1": 0.3, "NUCB2": 0.4, "ADTRP": 0.3, "SERINC5": 0.3, "MAL": 0.2, "PRKCA": 0.2,
    "LDHB": 0.15, "SATB1": 0.2, "CMTM8": 0.2, "TXK": 0.1, "NOG": 0.2, "LINC00402": 0.3,
    "C1orf228": 0.2, "PDE3B": 0.2, "EEF1A1": 0.05, "CHI3L2": 0.3, "SOX4": 0.1,
}

MEMORY = {
    "S100A4": 0.6, "ANXA1": 0.5, "IL32": 0.3, "KLRB1": 0.6, "GZMK": 0.5, "CCL5": 0.4,
    "AQP3": 0.4, "LGALS1": 0.3, "S100A11": 0.3, "S100A10": 0.3, "LMNA": 0.4, "ITGB1": 0.4,
    "VIM": 0.2, "AHNAK": 0.3, "TIMP1": 0.2, "PRDM1": 0.3, "MAF": 0.3, "CCR6": 0.4,
    "CXCR3": 0.3, "CD58": 0.2, "ANXA2": 0.3, "S100A6": 0.2, "EMP3": 0.2, "PLP2": 0.2,
    "GZMA": 0.3, "LGALS3": 0.2, "CXCR6": 0.4, "IFNG": 0.3, "RORA": 0.2, "PTGER2": 0.2,
    "MYO1F": 0.2, "SH3BGRL3": 0.1, "HOPX": 0.2, "CD99": 0.1, "TNFRSF25": 0.0,
    "IL7R": 0.1, "TRADD": 0.0, "PERP": 0.1, "TOB1": 0.0, "USP10": 0.0,
}

TREG = {
    "FOXP3": 2.0, "IL2RA": 1.2, "CTLA4": 1.2, "IKZF2": 1.0, "RTKN2": 1.0, "LAYN": 0.8,
    "FANK1": 0.6, "TIGIT": 0.8, "BATF": 0.5, "TNFRSF4": 0.6, "TNFRSF18": 0.6, "ICOS": 0.4,
    "CCR4": 0.5, "TBC1D4": 0.6, "DUSP4": 0.5, "CORO1B": 0.3, "PBXIP1": 0.3, "F5": 0.4,
    "ENTPD1": 0.5, "FCRL3": 0.5, "PMAIP1": 0.3, "TNFRSF1B": 0.4, "HACD1": 0.3,
    "BARX2": 0.3, "IL32": 0.2, "LGALS1": 0.1, "CTSC": 0.0, "GBP2": 0.0, "SAT1": 0.0,
    "HLA-DRB1": 0.0, "ZNF282": 0.0, "CD27": 0.1, "SOCS1": 0.0, "TRIB1": 0.2,
    "IL7R": -0.6, "CD40LG": -0.2,
}


def _add(W, row, genes, idx, scale=1.0):
    for g, w in genes.items():
        names = [g] + ALIASES.get(g, [])
        for n in names:
            if n in idx:
                W[row, idx[n]] += scale * w
                break


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    C = {c: k for k, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)

    _add(W0, C["B_cell"], B_CELL, idx)
    _add(W0, C["CD14_monocyte"], MONO, idx)
    _add(W0, C["CD34_progenitor"], CD34P, idx)
    _add(W0, C["NK_cell"], NK, idx)

    t_classes = ["CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg"]
    for c in t_classes:
        _add(W0, C[c], T_COMMON, idx)

    # CD4 memory: CD4 lineage, memory program up, naive program down
    k = C["CD4_memory_T"]
    _add(W0, k, CD4_AXIS, idx)
    _add(W0, k, MEMORY, idx, 1.0)
    _add(W0, k, NAIVE, idx, -1.0)

    # CD8 naive: CD8 lineage + naive program (CD45RA+ gate also contains some TEMRA cells,
    # so the memory program is only weakly penalised)
    k = C["CD8_naive_T"]
    _add(W0, k, CD8_AXIS, idx)
    _add(W0, k, NAIVE, idx, 0.5)
    _add(W0, k, MEMORY, idx, -0.2)

    # CD4 naive: CD4 lineage, naive up, memory down
    k = C["CD4_naive_T"]
    _add(W0, k, CD4_AXIS, idx)
    _add(W0, k, NAIVE, idx, 1.0)
    _add(W0, k, MEMORY, idx, -1.0)

    # Treg: CD4 lineage, Treg program, mostly memory-like phenotype, CD127 low
    k = C["Treg"]
    _add(W0, k, CD4_AXIS, idx)
    _add(W0, k, TREG, idx, 1.0)
    _add(W0, k, MEMORY, idx, 1.0)
    _add(W0, k, NAIVE, idx, -0.3)

    # Biases: absence of evidence. Treg-specific genes are sparsely detected, so a T cell with
    # no Treg gene detected should not be a Treg; naive score is offset because the memory
    # program genes (S100A4, IL32, ANXA1) are more abundant than the naive genes.
    b[C["B_cell"]] = -1.0
    b[C["CD14_monocyte"]] = -1.0
    b[C["CD34_progenitor"]] = -1.0
    b[C["NK_cell"]] = -1.0
    b[C["CD4_memory_T"]] = 0.0
    b[C["CD8_naive_T"]] = -0.5
    b[C["CD4_naive_T"]] = -0.5
    b[C["Treg"]] = -1.5

    return {"W0": W0, "b": b}
