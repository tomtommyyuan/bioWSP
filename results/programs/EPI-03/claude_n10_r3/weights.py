"""Hand-written lineage classifier from promoter methylation.

Idea: a CpG-poor promoter of a cell-type-specific gene is methylated in most cells and loses
methylation in the cells that express the gene. The model (build) has one hidden unit per
trusted marker gene (64 in all). The unit computes the gene's "drop": how far its promoter
methylation is below the training median, in units of (median - 1st percentile), using the table
in TASK.md (no labels went into it). The unit fires (ReLU) when the drop is above 0.4, and its
output is added, with a hand-set weight, to the logit of the lineage that expresses the gene.
Epithelium gets many units because it is a union of very different cell types. It also gets a
small bias, so it is the fallback class when no marker fires.

build_celltype_average is the first version, which averaged marker drops per cell type. It
scored worse on dev and is kept only for reference.
"""
import numpy as np

# gene: (1st percentile, median) over the training samples, copied from TASK.md
STATS = {
    "FABP4": (0.05, 0.73), "CD300LG": (0.12, 0.38), "RBP7": (0.04, 0.14), "AGER": (0.48, 0.81),
    "MS4A15": (0.31, 0.67), "SFTPC": (0.24, 0.75), "SFTPA1": (0.07, 0.74), "SFTPA2": (0.21, 0.70),
    "MS4A1": (0.05, 0.70), "FCRL1": (0.07, 0.50), "VPREB3": (0.40, 0.88),
    "LALBA": (0.63, 0.84), "BTN1A1": (0.67, 0.89),
    "MYBPC3": (0.05, 0.80), "TECRL": (0.05, 0.74), "TNNT2": (0.05, 0.56),
    "CDHR4": (0.41, 0.75), "CROCC2": (0.06, 0.57), "DNAH5": (0.27, 0.66), "UPK1A": (0.23, 0.74),
    "CYP2A13": (0.42, 0.68), "FXYD4": (0.41, 0.84), "AQP2": (0.70, 0.87),
    "AQP8": (0.04, 0.76), "MS4A12": (0.52, 0.82), "CD177": (0.12, 0.49),
    "SELE": (0.23, 0.81), "INSL5": (0.36, 0.84), "PYY": (0.21, 0.44),
    "GYPB": (0.60, 0.87), "SLC4A1": (0.56, 0.81),
    "AMY2A": (0.09, 0.89), "CELA2B": (0.06, 0.91), "CELA3A": (0.03, 0.86),
    "CCL11": (0.36, 0.72), "VEGFD": (0.23, 0.61), "GKN1": (0.14, 0.59), "ATP4B": (0.55, 0.84),
    "GHRL": (0.08, 0.72), "PAEP": (0.54, 0.80), "MMP26": (0.18, 0.48), "ANGPTL6": (0.06, 0.74),
    "MBL2": (0.43, 0.85), "CYP8B1": (0.11, 0.85), "CCL16": (0.09, 0.91), "IBSP": (0.21, 0.55),
    "TREM2": (0.18, 0.75), "MEPE": (0.61, 0.91), "GRIP1": (0.08, 0.65), "MUC2": (0.36, 0.81),
    "CLCA1": (0.42, 0.80), "DEFA4": (0.42, 0.80), "DEFA3": (0.45, 0.83), "DEFA1B": (0.28, 0.80),
    "TRAF1": (0.02, 0.78), "LRRC15": (0.13, 0.26), "MMRN1": (0.03, 0.59), "UPK3B": (0.05, 0.53),
    "MUC7": (0.36, 0.64), "NCR1": (0.11, 0.40), "FGFBP2": (0.25, 0.53), "SH2D1B": (0.65, 0.86),
    "PCDH15": (0.03, 0.19), "OPALIN": (0.29, 0.78), "MOG": (0.34, 0.81), "ST18": (0.17, 0.83),
    "UCMA": (0.32, 0.68), "ADRB3": (0.07, 0.14), "INS": (0.28, 0.78), "PPY": (0.71, 0.86),
    "SLC30A8": (0.03, 0.81), "BEST4": (0.71, 0.86), "KCNMB1": (0.04, 0.44),
    "IGLV1-50": (0.43, 0.65), "IGKV1D-13": (0.53, 0.85), "IGHV2-70": (0.38, 0.60),
    "KLK3": (0.42, 0.66), "ACP3": (0.04, 0.39), "KLK2": (0.53, 0.74), "FABP6": (0.56, 0.75),
    "MEP1B": (0.16, 0.77), "RBP2": (0.22, 0.94), "SLC22A6": (0.35, 0.73), "CLTRN": (0.04, 0.47),
    "SLC22A12": (0.37, 0.71), "S100B": (0.05, 0.63), "OVGP1": (0.35, 0.67),
    "CA6": (0.68, 0.93), "SMR3B": (0.24, 0.75), "PRB3": (0.62, 0.88),
    "MYL1": (0.56, 0.81), "MYH2": (0.20, 0.58), "MYOG": (0.60, 0.86),
    "LCE2B": (0.40, 0.69), "IGFL1": (0.34, 0.62), "KPRP": (0.31, 0.60), "LIPN": (0.18, 0.82),
    "KRTAP1-1": (0.26, 0.67),
    "TRBV6-5": (0.42, 0.75), "TRBV6-6": (0.16, 0.81), "TRAV13-1": (0.57, 0.78),
    "PTCRA": (0.27, 0.82), "DEFA6": (0.43, 0.83), "DEFA5": (0.44, 0.74), "ITLN2": (0.59, 0.80),
    "LILRA4": (0.46, 0.77), "PLD4": (0.15, 0.85), "FPR2": (0.37, 0.63), "LILRA5": (0.32, 0.57),
    "CLEC9A": (0.67, 0.92), "CD1E": (0.07, 0.34),
}

# unit name: (lineage, marker genes)
UNITS = {
    # epithelial cell types
    "hepatocyte": ("epithelial", ["MBL2", "CYP8B1", "CCL16", "ANGPTL6"]),
    "acinar": ("epithelial", ["AMY2A", "CELA2B", "CELA3A"]),
    "lung_alveolar": ("epithelial", ["SFTPC", "SFTPA1", "SFTPA2", "AGER", "MS4A15"]),
    "ciliated_airway": ("epithelial", ["CDHR4", "CROCC2", "DNAH5", "CYP2A13"]),
    "colon": ("epithelial", ["AQP8", "MS4A12", "MUC2", "CLCA1", "BEST4"]),
    "small_intestine": ("epithelial", ["RBP2", "MEP1B", "FABP6", "DEFA5", "DEFA6", "ITLN2"]),
    "stomach": ("epithelial", ["GKN1", "ATP4B"]),
    "kidney": ("epithelial", ["AQP2", "FXYD4", "SLC22A6", "SLC22A12", "CLTRN"]),
    "urothelium": ("epithelial", ["UPK1A", "UPK3B"]),
    "prostate": ("epithelial", ["KLK3", "ACP3", "KLK2"]),
    "breast": ("epithelial", ["LALBA", "BTN1A1"]),
    "squamous": ("epithelial", ["LCE2B", "IGFL1", "KPRP", "LIPN", "KRTAP1-1"]),
    "salivary": ("epithelial", ["MUC7", "SMR3B", "PRB3", "CA6"]),
    "mullerian": ("epithelial", ["PAEP", "MMP26", "OVGP1"]),
    # endothelium
    "endothelium": ("endothelial", ["CD300LG", "RBP7", "SELE", "MMRN1", "FABP4"]),
    # lymphoid
    "b_cell": ("lymphoid", ["MS4A1", "FCRL1", "VPREB3", "IGLV1-50", "IGKV1D-13", "IGHV2-70"]),
    "t_cell": ("lymphoid", ["TRAF1", "PTCRA", "TRBV6-5", "TRBV6-6", "TRAV13-1"]),
    "nk_cell": ("lymphoid", ["NCR1", "FGFBP2", "SH2D1B", "TRAF1"]),
    # myeloid
    "granulocyte": ("myeloid", ["CD177", "DEFA4", "DEFA3", "DEFA1B", "FPR2", "LILRA5"]),
    "monocyte_macrophage": ("myeloid", ["FPR2", "LILRA5", "TREM2", "PLD4"]),
    "erythroid": ("myeloid", ["GYPB", "SLC4A1"]),
    # mesenchymal
    "adipocyte": ("mesenchymal", ["ADRB3"]),
    "osteoblast": ("mesenchymal", ["IBSP", "MEPE", "UCMA"]),
    "fibroblast": ("mesenchymal", ["CCL11", "VEGFD", "LRRC15"]),
    "smooth_muscle": ("mesenchymal", ["KCNMB1"]),
    # neural
    "oligodendrocyte": ("neural", ["OPALIN", "MOG", "ST18", "S100B", "PCDH15"]),
    "neuron": ("neural", ["GRIP1", "S100B"]),
    # endocrine
    "islet": ("endocrine", ["SLC30A8", "INS", "PPY", "PYY", "GHRL"]),
    "enteroendocrine": ("endocrine", ["PYY", "INSL5", "GHRL"]),
    # striated muscle
    "cardiomyocyte": ("striated_muscle", ["MYBPC3", "TECRL", "TNNT2"]),
    "skeletal_muscle": ("striated_muscle", ["MYL1", "MYH2", "MYOG", "TECRL"]),
}

MIN_SCALE = 0.2    # floor on (median - 1st pct) so tiny ranges are not over-amplified
THRESHOLD = 0.25   # mean normalised drop a cell-type unit needs before it fires
EPI_BIAS = 0.05    # fallback class when no unit fires


# One hidden unit per marker gene: relu(drop_g - GENE_THRESHOLD), weighted into its lineage.
# lineage: [(gene, weight)]; weight 1 = trusted marker, lower = plausible but less certain.
GENE_UNITS = {
    "epithelial": [("CELA3A", 1), ("CELA2B", 1), ("AMY2A", 1),          # pancreatic acinar
                   ("CCL16", 1), ("CYP8B1", 1), ("ANGPTL6", 1), ("MBL2", 0.6),  # hepatocyte
                   ("AQP8", 1), ("RBP2", 0.8), ("MEP1B", 0.8),           # colon / small intestine
                   ("SFTPA1", 1), ("SFTPC", 0.8),                         # lung alveolar
                   ("CROCC2", 0.6), ("UPK1A", 0.6), ("CLTRN", 0.6),       # ciliated, urothelium, kidney
                   ("GKN1", 0.6), ("LIPN", 0.6),                          # stomach, keratinocyte
                   ("ACP3", 0.6), ("KLK3", 0.6),                          # prostate
                   ("SFTPA2", 0.6), ("MS4A12", 0.6),                      # lung, colon
                   ("UPK3B", 0.6), ("FXYD4", 0.6), ("SLC22A6", 0.6),      # urothelium, kidney
                   ("KPRP", 0.6), ("ATP4B", 0.6)],                        # keratinocyte, stomach
    # FABP4 is also an adipocyte gene, so it counts for endothelium only in part
    "endothelial": [("FABP4", 0.8), ("MMRN1", 1), ("SELE", 0.8), ("CD300LG", 0.6)],
    "lymphoid": [("TRAF1", 1), ("MS4A1", 0.8), ("FCRL1", 0.6), ("NCR1", 0.6), ("VPREB3", 0.6)],
    "myeloid": [("FPR2", 1), ("LILRA5", 1), ("CD177", 0.8), ("DEFA1B", 0.6), ("TREM2", 0.6),
                ("PLD4", 0.6), ("GYPB", 0.6), ("SLC4A1", 0.6)],         # last two: erythroid
    "mesenchymal": [("KCNMB1", 1.2), ("CCL11", 1), ("VEGFD", 1), ("IBSP", 0.6), ("ADRB3", 0.8),
                    ("LRRC15", 0.6), ("FABP4", 0.3)],
    # ST18 is also an islet transcription factor
    "neural": [("S100B", 0.8), ("GRIP1", 0.8), ("OPALIN", 1), ("MOG", 1), ("ST18", 0.3),
               ("PCDH15", 0.6)],
    "endocrine": [("SLC30A8", 2), ("INS", 1.5), ("PYY", 0.6), ("GHRL", 0.5)],
    # TNNT2 left out: also expressed in smooth muscle
    "striated_muscle": [("MYBPC3", 1), ("TECRL", 1), ("MYH2", 0.8), ("MYL1", 0.6)],
}
GENE_THRESHOLD = 0.4
FALLBACK_BIAS = 0.1


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    units = [(lin, g, w) for lin, lst in GENE_UNITS.items() for g, w in lst if g in idx]
    H = len(units)
    W1 = np.zeros((H, len(features)))
    b1 = np.zeros(H)
    W2 = np.zeros((len(classes), H))
    for h, (lin, g, w) in enumerate(units):
        p1, med = STATS[g]
        s = max(med - p1, MIN_SCALE)
        W1[h, idx[g]] = -1.0 / s
        b1[h] = med / s - GENE_THRESHOLD
        W2[cidx[lin], h] = w
    b = np.zeros(len(classes))
    b[cidx["epithelial"]] = FALLBACK_BIAS
    return {"W0": np.zeros((len(classes), len(features))), "b": b, "W1": W1, "b1": b1, "W2": W2}


def build_celltype_average(features, classes):
    """First version (not used): one unit per cell type averaging its markers' drops."""
    return _build(features, classes, UNITS, THRESHOLD, EPI_BIAS)


def _build(features, classes, UNITS, THRESHOLD, EPI_BIAS):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    n_f, n_c = len(features), len(classes)
    names = list(UNITS)
    H = len(names)
    W1 = np.zeros((H, n_f))
    b1 = np.zeros(H)
    W2 = np.zeros((n_c, H))
    for h, name in enumerate(names):
        lineage, genes = UNITS[name]
        genes = [g for g in genes if g in idx]
        for g in genes:
            p1, med = STATS[g]
            s = max(med - p1, MIN_SCALE)
            # drop = (med - x) / s, averaged over the unit's genes
            W1[h, idx[g]] += -1.0 / (s * len(genes))
            b1[h] += med / (s * len(genes))
        b1[h] -= THRESHOLD
        W2[cidx[lineage], h] = 1.0
    W0 = np.zeros((n_c, n_f))
    b = np.zeros(n_c)
    b[cidx["epithelial"]] = EPI_BIAS
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
