"""A deterministic, manually specified promoter-methylation classifier.

No observations, labels, fitted parameters, file access, or random numbers are
used by build(). The reference values below are copied from TASK.md; all marker
assignments, thresholds, and strengths are hand chosen.
"""

import numpy as np


# (training 1st percentile, training median), as supplied in the task. These
# unlabeled summaries calibrate methylation contrasts, not class associations.
# Genes absent from this table have exactly zero weight.
_REFERENCE = {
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
    "MRGPRX3": (0.33, 0.60),
    "MMP10": (0.03, 0.25),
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
    "KRTAP1-1": (0.26, 0.67),
    "SELE": (0.23, 0.81),
    "INSL5": (0.36, 0.84),
    "LCN15": (0.25, 0.77),
    "PYY": (0.21, 0.44),
    "GYPB": (0.60, 0.87),
    "SLC4A1": (0.56, 0.81),
    "OR14I1": (0.45, 0.71),
    "MCHR2": (0.09, 0.16),
    "AMY2A": (0.09, 0.89),
    "CELA2B": (0.06, 0.91),
    "CELA3A": (0.03, 0.86),
    "CLDN19": (0.12, 0.73),
    "CCL11": (0.36, 0.72),
    "VEGFD": (0.23, 0.61),
    "GKN1": (0.14, 0.59),
    "ATP4B": (0.55, 0.84),
    "GHRL": (0.08, 0.72),
    "PAEP": (0.54, 0.80),
    "MMP26": (0.18, 0.48),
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
    "CCL21": (0.52, 0.88),
    "MMRN1": (0.03, 0.59),
    "P2RY12": (0.11, 0.83),
    "SMIM35": (0.06, 0.85),
    "MUC7": (0.36, 0.64),
    "NCR1": (0.11, 0.40),
    "FGFBP2": (0.25, 0.53),
    "SH2D1B": (0.65, 0.86),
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
    "FABP6": (0.56, 0.75),
    "MEP1B": (0.16, 0.77),
    "RBP2": (0.22, 0.94),
    "SLC22A6": (0.35, 0.73),
    "CLTRN": (0.04, 0.47),
    "SLC22A12": (0.37, 0.71),
    "S100B": (0.05, 0.63),
    "OVGP1": (0.35, 0.67),
    "SCGB1D1": (0.34, 0.62),
    "CA6": (0.68, 0.93),
    "SMR3B": (0.24, 0.75),
    "PRB3": (0.62, 0.88),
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
    "LILRA4": (0.46, 0.77),
    "PTCRA": (0.27, 0.82),
    "PLD4": (0.15, 0.85),
    "FPR2": (0.37, 0.63),
    "LILRA5": (0.32, 0.57),
    "LIPN": (0.18, 0.82),
}


# Each row is (description, output strengths, relative marker weights,
# activation threshold, saturation flag). Marker weights are normalized within
# a group. Independent groups can each support the same lineage.
#
# Epithelial groups use a slightly higher threshold because this diverse class
# has more opportunities to accumulate incidental evidence. Minority lineages
# receive comparable or greater strengths, not frequency-proportional priors.
_MODULES = (
    ("alveolar_I", {"epithelial": 2.4},
     {"AGER": .50, "MS4A15": .35, "ALPP": .15}, .40, True),
    ("alveolar_II", {"epithelial": 2.7},
     {"SFTPC": .40, "SFTPA1": .35, "SFTPA2": .25}, .40, False),
    ("pancreatic_acinar", {"epithelial": 2.8},
     {"AMY2A": .30, "CELA2B": .35, "CELA3A": .35}, .40, False),
    ("hepatocyte", {"epithelial": 2.8},
     {"CYP8B1": .40, "CCL16": .40, "MBL2": .20}, .40, False),
    ("colonocyte", {"epithelial": 2.5},
     {"AQP8": .75, "MS4A12": .25}, .40, False),
    ("absorptive_intestine", {"epithelial": 2.5},
     {"MEP1B": .45, "RBP2": .40, "FABP6": .15}, .40, False),
    ("goblet", {"epithelial": 2.4},
     {"MUC2": .50, "CLCA1": .50}, .40, False),
    ("intestinal_defensins", {"epithelial": 2.2},
     {"DEFA5": .50, "DEFA6": .40, "ITLN2": .10}, .40, True),
    ("proximal_tubule", {"epithelial": 2.5},
     {"SLC22A6": .40, "SLC22A12": .35, "CLTRN": .25}, .40, False),
    ("collecting_duct", {"epithelial": 2.2},
     {"FXYD4": .65, "AQP2": .35}, .40, True),
    ("urothelial_club", {"epithelial": 2.3},
     {"UPK1A": .80, "CYP2A13": .20}, .40, False),
    ("ciliated_epithelium", {"epithelial": 2.3},
     {"DNAH5": .50, "CROCC2": .30, "CDHR4": .20}, .40, False),
    ("gastric", {"epithelial": 2.3},
     {"GKN1": .70, "ATP4B": .30}, .40, False),
    ("prostate", {"epithelial": 2.4},
     {"KLK3": .40, "KLK2": .30, "ACP3": .30}, .40, True),
    ("mammary_secretory", {"epithelial": 2.2},
     {"LALBA": .60, "BTN1A1": .40}, .40, True),
    ("keratinocyte", {"epithelial": 2.6},
     {"KPRP": .35, "LIPN": .30, "LCE2B": .20, "IGFL1": .15}, .40, True),
    ("basal_skin", {"epithelial": 1.8},
     {"MRGPRX3": .50, "MMP10": .30, "KRTAP1-1": .20}, .40, False),
    ("reproductive_secretory", {"epithelial": 2.1},
     {"PAEP": .45, "MMP26": .35, "OVGP1": .20}, .40, True),
    ("salivary_secretory", {"epithelial": 2.2},
     {"MUC7": .25, "SMR3B": .35, "SCGB1D1": .20,
      "CA6": .10, "PRB3": .10}, .40, True),
    ("biliary_ductal", {"epithelial": 2.0},
     {"UGT2B28": .80, "CHST4": .20}, .40, False),
    ("renal_junction", {"epithelial": 1.8},
     {"CLDN19": 1.0}, .40, False),

    # Vascular beds need not express all three of these marker programs.
    ("vascular_selectin", {"endothelial": 2.9},
     {"SELE": 1.0}, .35, False),
    ("capillary", {"endothelial": 2.8},
     {"CD300LG": 1.0}, .30, False),
    ("vascular_lymphatic", {"endothelial": 2.7},
     {"MMRN1": .80, "CCL21": .20}, .35, False),

    ("B_cell", {"lymphoid": 3.6},
     {"MS4A1": .45, "FCRL1": .35, "VPREB3": .20}, .35, False),
    ("T_cell", {"lymphoid": 3.8},
     {"TRBV6-6": .55, "TRBV6-5": .30, "TRAV13-1": .15}, .28, True),
    ("NK_cytotoxic", {"lymphoid": 3.6},
     {"NCR1": .50, "FGFBP2": .35, "SH2D1B": .15}, .30, True),

    ("monocyte", {"myeloid": 3.6},
     {"FPR2": .60, "LILRA5": .40}, .30, True),
    ("granulocyte", {"myeloid": 3.6},
     {"DEFA4": .30, "DEFA3": .30, "DEFA1B": .30, "CD177": .10}, .35, False),
    ("macrophage", {"myeloid": 2.7},
     {"TREM2": 1.0}, .35, False),
    ("microglia", {"myeloid": 3.3},
     {"P2RY12": .55, "SMIM35": .45}, .35, False),
    ("plasmacytoid_myeloid", {"myeloid": 3.0},
     {"PLD4": .45, "LILRA4": .40, "PTCRA": .15}, .35, False),
    ("erythroid", {"myeloid": 3.1},
     {"GYPB": .50, "SLC4A1": .50}, .30, True),
    ("antigen_presenting", {"myeloid": 1.1, "lymphoid": .15},
     {"CD1E": 1.0}, .35, False),

    # FABP4 also occurs in capillary endothelium. Other vascular markers can
    # therefore distinguish that shared signal from an adipocyte program.
    ("adipose_shared", {"mesenchymal": 2.3, "endothelial": .65},
     {"FABP4": 1.0}, .35, False),
    ("fibroblast", {"mesenchymal": 3.4},
     {"CCL11": .60, "VEGFD": .40}, .35, False),
    ("smooth_muscle_pericyte", {"mesenchymal": 3.2},
     {"KCNMB1": 1.0}, .35, False),
    ("bone_matrix", {"mesenchymal": 2.2},
     {"IBSP": .40, "UCMA": .40, "MEPE": .20}, .35, True),

    # Receptor evidence is deliberately weaker than the glial/synaptic groups.
    # The small MCHR2 range is NOT amplified beyond the common 0.30 scale floor.
    ("neuronal_receptors", {"neural": 1.9},
     {"OR14I1": .85, "MCHR2": .15}, .30, True),
    ("neuronal_synaptic", {"neural": 3.1},
     {"GRIP1": .85, "MEPE": .15}, .35, False),
    ("oligodendrocyte", {"neural": 3.7},
     {"OPALIN": .35, "MOG": .35, "ST18": .30}, .35, False),
    ("glial_support", {"neural": 1.7},
     {"S100B": 1.0}, .35, False),

    # A shared islet transporter avoids requiring insulin for alpha/delta cells.
    ("pancreatic_islet", {"endocrine": 3.4},
     {"SLC30A8": 1.0}, .35, False),
    ("islet_hormone", {"endocrine": 2.4},
     {"INS": .85, "PPY": .15}, .35, False),
    ("enteroendocrine", {"endocrine": 3.3},
     {"INSL5": .50, "PYY": .35, "LCN15": .15}, .35, False),
    ("ghrelin_support", {"endocrine": 1.5},
     {"GHRL": 1.0}, .40, False),

    ("cardiomyocyte", {"striated_muscle": 3.8},
     {"MYBPC3": .40, "TECRL": .35, "TNNT2": .25}, .35, False),
    ("skeletal_muscle", {"striated_muscle": 3.8},
     {"MYH2": .50, "MYL1": .30, "MYOG": .20}, .30, True),

    # Activation-associated immune evidence alone should not dominate a call.
    ("shared_immune", {"lymphoid": .65, "myeloid": .65},
     {"TRAF1": 1.0}, .40, False),
)


def build(features, classes):
    """Return W0, b, W1, b1, W2 in the supplied feature/class order.

    For each marker g, d_g = (median_g - x_g) / max(median_g - p01_g, .30).
    A module forms the weighted average d of its markers. Its evidence is
    relu(d - threshold) / (1 - threshold). Selected modules subtract
    relu(d - 1) / (1 - threshold), capping their evidence at one.
    """
    feature_index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    expected_classes = {
        "epithelial", "endothelial", "lymphoid", "myeloid",
        "mesenchymal", "neural", "endocrine", "striated_muscle",
    }
    if len(feature_index) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 8 or set(classes) != expected_classes:
        raise ValueError("Expected the eight lineage classes specified in TASK.md")
    missing = set(_REFERENCE) - set(feature_index)
    if missing:
        raise ValueError("Missing marker genes: " + ", ".join(sorted(missing)))

    rows, offsets, outputs = [], [], []
    for _, strengths, markers, threshold, capped in _MODULES:
        row = np.zeros(len(features), dtype=np.float64)
        offset = 0.0
        total = sum(markers.values())
        for gene, relative_weight in markers.items():
            low, median = _REFERENCE[gene]
            coefficient = relative_weight / total / max(median - low, 0.30)
            row[feature_index[gene]] = -coefficient
            offset += coefficient * median

        output = np.zeros(len(classes), dtype=np.float64)
        for lineage, strength in strengths.items():
            output[class_index[lineage]] = strength / (1.0 - threshold)
        rows.append(row)
        offsets.append(offset - threshold)
        outputs.append(output)
        if capped:
            rows.append(row.copy())
            offsets.append(offset - 1.0)
            outputs.append(-output)

    if not 1 <= len(rows) <= 64:
        raise ValueError("Hidden layer exceeds the task's size limit")

    bias = np.zeros(len(classes), dtype=np.float64)
    # A weak fallback, not a log-frequency prior; other lineages need evidence.
    bias[class_index["epithelial"]] = 0.12
    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": bias,
        "W1": np.stack(rows),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": np.stack(outputs, axis=1),
    }
