"""Hand-written promoter-methylation rules; no learning or runtime file access.

Each hidden module measures coordinated demethylation of a small, biologically
related marker group. Its reference points are copied from TASK.md, not estimated
by this program. All groupings, thresholds and strengths are manual choices.
"""

import numpy as np


# (training 1st percentile, training median), supplied without labels in TASK.md.
# A 0.25 floor on the normalization span prevents narrow ranges from dominating.
# Near-constitutively unmethylated CpG-island promoters are deliberately omitted.
REFERENCE = {
    "FABP4": (0.05, 0.73),
    "CD300LG": (0.12, 0.38),
    "AGER": (0.48, 0.81),
    "ALPP": (0.48, 0.80),
    "MS4A15": (0.31, 0.67),
    "SFTPC": (0.24, 0.75),
    "SFTPA1": (0.07, 0.74),
    "SFTPA2": (0.21, 0.70),
    "MS4A1": (0.05, 0.70),
    "FCRL1": (0.07, 0.50),
    "VPREB3": (0.40, 0.88),
    "LALBA": (0.63, 0.84),
    "BTN1A1": (0.67, 0.89),
    "MYBPC3": (0.05, 0.80),
    "TECRL": (0.05, 0.74),
    "TNNT2": (0.05, 0.56),
    "UGT2B28": (0.16, 0.81),
    "CHST4": (0.03, 0.27),
    "CDHR4": (0.41, 0.75),
    "CROCC2": (0.06, 0.57),
    "DNAH5": (0.27, 0.66),
    "UPK1A": (0.23, 0.74),
    "CYP2A13": (0.42, 0.68),
    "FXYD4": (0.41, 0.84),
    "AQP2": (0.70, 0.87),
    "AQP8": (0.04, 0.76),
    "MS4A12": (0.52, 0.82),
    "CD177": (0.12, 0.49),
    "TMEM207": (0.28, 0.90),
    "SELE": (0.23, 0.81),
    "INSL5": (0.36, 0.84),
    "LCN15": (0.25, 0.77),
    "PYY": (0.21, 0.44),
    "GYPB": (0.60, 0.87),
    "SLC4A1": (0.56, 0.81),
    "OR14I1": (0.45, 0.71),
    "AMY2A": (0.09, 0.89),
    "CELA2B": (0.06, 0.91),
    "CELA3A": (0.03, 0.86),
    "CCL11": (0.36, 0.72),
    "VEGFD": (0.23, 0.61),
    "GKN1": (0.14, 0.59),
    "ATP4B": (0.55, 0.84),
    "GHRL": (0.08, 0.72),
    "MBL2": (0.43, 0.85),
    "CYP8B1": (0.11, 0.85),
    "CCL16": (0.09, 0.91),
    "IBSP": (0.21, 0.55),
    "TREM2": (0.18, 0.75),
    "MEPE": (0.61, 0.91),
    "GRIP1": (0.08, 0.65),
    "MUC2": (0.36, 0.81),
    "CLCA1": (0.42, 0.80),
    "DEFA4": (0.42, 0.80),
    "DEFA3": (0.45, 0.83),
    "DEFA1B": (0.28, 0.80),
    "CD1E": (0.07, 0.34),
    "TRAF1": (0.02, 0.78),
    "LRRC15": (0.13, 0.26),
    "MMRN1": (0.03, 0.59),
    "P2RY12": (0.11, 0.83),
    "SMIM35": (0.06, 0.85),
    "NCR1": (0.11, 0.40),
    "FGFBP2": (0.25, 0.53),
    "SH2D1B": (0.65, 0.86),
    "PCDH15": (0.03, 0.19),
    "OPALIN": (0.29, 0.78),
    "MOG": (0.34, 0.81),
    "ST18": (0.17, 0.83),
    "UCMA": (0.32, 0.68),
    "INS": (0.28, 0.78),
    "PPY": (0.71, 0.86),
    "SLC30A8": (0.03, 0.81),
    "KCNMB1": (0.04, 0.44),
    "KLK3": (0.42, 0.66),
    "ACP3": (0.04, 0.39),
    "KLK2": (0.53, 0.74),
    "MEP1B": (0.16, 0.77),
    "SLC22A6": (0.35, 0.73),
    "CLTRN": (0.04, 0.47),
    "SLC22A12": (0.37, 0.71),
    "S100B": (0.05, 0.63),
    "MYL1": (0.56, 0.81),
    "MYH2": (0.20, 0.58),
    "MYOG": (0.60, 0.86),
    "LCE2B": (0.40, 0.69),
    "IGFL1": (0.34, 0.62),
    "KPRP": (0.31, 0.60),
    "TRBV6-5": (0.42, 0.75),
    "TRBV6-6": (0.16, 0.81),
    "TRAV13-1": (0.57, 0.78),
    "DEFA6": (0.43, 0.83),
    "DEFA5": (0.44, 0.74),
    "ITLN2": (0.59, 0.80),
    "FPR2": (0.37, 0.63),
    "LILRA5": (0.32, 0.57),
    "LIPN": (0.18, 0.82),
}


# Entries: description, relative marker weights, class strengths, gate, cap.
# Strength is the logit contribution at normalized group evidence equal to one.
# A capped module contributes no more than its stated strength. Related markers
# share a gate, while different subtypes have separate gates (a soft OR).
MODULES = (
    # Epithelial: fairly selective gates because this is a broad union of organs.
    ("hepatocytes", {"CYP8B1": 4, "CCL16": 4, "MBL2": 2},
     {"epithelial": 1.45}, 0.40, False),
    ("pancreatic acinar", {"AMY2A": 3, "CELA2B": 3, "CELA3A": 4},
     {"epithelial": 1.45}, 0.40, False),
    ("alveolar type II", {"SFTPC": 3, "SFTPA1": 4, "SFTPA2": 3},
     {"epithelial": 1.15}, 0.40, False),
    ("alveolar type I", {"AGER": 4, "ALPP": 2.5, "MS4A15": 3.5},
     {"epithelial": 0.95}, 0.40, True),
    ("ciliated epithelium", {"CDHR4": 2.5, "CROCC2": 4.5, "DNAH5": 3},
     {"epithelial": 1.05}, 0.40, True),
    ("biliary and ductal", {"UGT2B28": 7, "CHST4": 3},
     {"epithelial": 1.05}, 0.40, False),
    ("collecting and distal tubules", {"FXYD4": 4.5, "TMEM207": 3.5, "AQP2": 2},
     {"epithelial": 1.10}, 0.40, True),
    ("proximal tubules", {"SLC22A6": 3.5, "CLTRN": 4, "SLC22A12": 2.5},
     {"epithelial": 1.25}, 0.40, True),
    ("absorptive intestine", {"AQP8": 5.5, "MS4A12": 2.5, "MEP1B": 2},
     {"epithelial": 1.15}, 0.40, True),
    ("goblet cells", {"MUC2": 5.5, "CLCA1": 4.5},
     {"epithelial": 1.00}, 0.42, True),
    ("Paneth cells", {"DEFA5": 3.5, "DEFA6": 4.5, "ITLN2": 2},
     {"epithelial": 0.95}, 0.45, True),
    ("prostate", {"KLK3": 3.5, "ACP3": 4, "KLK2": 2.5},
     {"epithelial": 1.10}, 0.40, True),
    ("keratinocytes", {"KPRP": 3, "LCE2B": 2.5, "IGFL1": 1.5, "LIPN": 3},
     {"epithelial": 1.25}, 0.35, True),
    ("gastric epithelium", {"GKN1": 7, "ATP4B": 3},
     {"epithelial": 0.95}, 0.45, True),
    ("mammary secretory", {"LALBA": 6.5, "BTN1A1": 3.5},
     {"epithelial": 0.85}, 0.50, True),
    ("urothelial and club", {"UPK1A": 7, "CYP2A13": 3},
     {"epithelial": 1.05}, 0.42, True),

    # FABP4 alone cannot establish endothelial identity: adipocytes also use it.
    ("vascular endothelium", {"SELE": 4.5, "MMRN1": 4, "CD300LG": 1.5},
     {"endothelial": 1.90}, 0.25, False),
    ("capillary support", {"CD300LG": 6.5, "FABP4": 3.5},
     {"endothelial": 0.80}, 0.40, True),

    # B, T and NK have distinct marker programs, so never require all three.
    ("B cells", {"MS4A1": 4, "FCRL1": 3.5, "VPREB3": 2.5},
     {"lymphoid": 1.95}, 0.30, False),
    ("T cells", {"TRBV6-6": 5.5, "TRBV6-5": 3, "TRAV13-1": 1.5},
     {"lymphoid": 2.00}, 0.27, True),
    ("NK and cytotoxic lymphocytes", {"NCR1": 4.5, "FGFBP2": 4, "SH2D1B": 1.5},
     {"lymphoid": 1.75}, 0.30, True),

    # Granulocytes, macrophages and erythroid progenitors belong to myeloid.
    # CD177 needs defensin support because intestinal cells can also express it.
    ("granulocytes", {"DEFA4": 3, "DEFA3": 2, "DEFA1B": 3, "CD177": 2},
     {"myeloid": 1.80}, 0.30, True),
    ("monocytes", {"FPR2": 4, "LILRA5": 4, "TREM2": 2},
     {"myeloid": 1.70}, 0.30, True),
    ("macrophages", {"TREM2": 7.5, "CD1E": 2.5},
     {"myeloid": 1.40}, 0.35, False),
    ("erythroid progenitors", {"GYPB": 5.5, "SLC4A1": 4.5},
     {"myeloid": 1.85}, 0.30, True),
    ("microglial macrophages", {"P2RY12": 5.5, "SMIM35": 4.5},
     {"myeloid": 1.45}, 0.40, False),
    # Weak, shared immune evidence cannot decide lymphoid versus myeloid.
    ("immune support", {"TRAF1": 1},
     {"lymphoid": 0.45, "myeloid": 0.45}, 0.50, False),

    ("adipocytes", {"FABP4": 1},
     {"mesenchymal": 1.50}, 0.30, False),
    ("fibroblasts", {"CCL11": 5, "VEGFD": 4, "LRRC15": 1},
     {"mesenchymal": 1.60}, 0.25, True),
    ("smooth muscle and pericytes", {"KCNMB1": 1},
     {"mesenchymal": 1.55}, 0.30, False),
    ("osteoblastic matrix", {"IBSP": 5, "MEPE": 2.5, "UCMA": 2.5},
     {"mesenchymal": 1.55}, 0.30, True),

    # Oligodendrocytes are neural; CNS macrophages above are myeloid.
    # The available neuronal markers are weaker than the oligodendrocyte panel.
    ("oligodendrocytes", {"OPALIN": 3, "MOG": 3, "ST18": 4},
     {"neural": 2.00}, 0.25, True),
    ("neuronal support", {"GRIP1": 7, "OR14I1": 3},
     {"neural": 1.70}, 0.25, True),
    ("additional neural support", {"S100B": 6.5, "PCDH15": 3.5},
     {"neural": 0.75}, 0.35, False),

    # Islet zinc transport is more broadly useful than insisting on INS alone.
    ("pancreatic islets", {"SLC30A8": 6.5, "INS": 3, "PPY": 0.5},
     {"endocrine": 2.00}, 0.25, False),
    ("intestinal endocrine", {"INSL5": 5, "PYY": 3.5, "LCN15": 1.5},
     {"endocrine": 1.80}, 0.30, True),
    ("ghrelin-producing endocrine", {"GHRL": 1},
     {"endocrine": 1.05}, 0.50, False),

    ("cardiac muscle", {"MYBPC3": 4, "TECRL": 3.5, "TNNT2": 2.5},
     {"striated_muscle": 2.05}, 0.25, False),
    ("skeletal muscle", {"MYH2": 4.5, "MYL1": 3, "MYOG": 2.5},
     {"striated_muscle": 1.95}, 0.25, True),
)


def build(features, classes):
    """Compile the fixed rules into the requested one-hidden-layer network.

    For group weights a_g summing to one, define
        e = sum_g a_g * (median_g - x_g) / max(median_g - p01_g, .25).
    Its evidence is relu(e - gate) / (1 - gate), optionally capped at one.
    A cap is exactly [relu(e - gate) - relu(e - 1)] / (1 - gate),
    requiring two hidden units and no extra layer or input preprocessing.
    """
    idx = {gene: i for i, gene in enumerate(features)}
    cidx = {label: i for i, label in enumerate(classes)}
    if len(idx) != len(features) or len(cidx) != len(classes):
        raise ValueError("Feature and class names must be unique")

    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    # A small fallback for unrepresented epithelial subtypes, not log class priors.
    bias[cidx["epithelial"]] = 0.12
    hidden_rows, hidden_biases, output_columns = [], [], []

    for _name, markers, targets, gate, capped in MODULES:
        row = np.zeros(len(features), dtype=np.float64)
        center = 0.0
        total = float(sum(markers.values()))
        for gene, relative_weight in markers.items():
            low, median = REFERENCE[gene]
            scale = max(median - low, 0.25)
            coefficient = relative_weight / (total * scale)
            row[idx[gene]] = -coefficient
            center += coefficient * median

        output = np.zeros(len(classes), dtype=np.float64)
        for label, strength in targets.items():
            output[cidx[label]] = strength / (1.0 - gate)
        hidden_rows.append(row)
        hidden_biases.append(center - gate)
        output_columns.append(output)
        if capped:
            hidden_rows.append(row.copy())
            hidden_biases.append(center - 1.0)
            output_columns.append(-output)

    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError("Hand-written rule set exceeds the hidden-unit budget")
    return {
        "W0": w0,
        "b": bias,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": np.stack(output_columns, axis=1),
    }
